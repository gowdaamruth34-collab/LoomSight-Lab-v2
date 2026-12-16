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
from typing import Dict, List, Optional, Tuple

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
TARGET_CLASSES = ("broken_end", "hole")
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


def discover_dataset() -> Tuple[dict, List[str], List[dict], List[dict], List[dict]]:
    global _DATASET_CONTENT_FINGERPRINT
    _DATASET_CONTENT_FINGERPRINT = None
    data_yaml = DATASET_ROOT / "data.yaml"
    config, class_names = load_names(data_yaml)
    if not SOURCE_GROUPS_PATH.is_file():
        raise FileNotFoundError(f"Missing source-group manifest: {SOURCE_GROUPS_PATH}")
    source_index, bdfd_report, _raw_root = load_source_maps()
    target_ids = {
        class_name: class_names.index(class_name)
        for class_name in TARGET_CLASSES
        if class_name in class_names
    }
    if set(target_ids) != set(TARGET_CLASSES):
        raise ValueError(
            f"Dataset is missing required review classes {TARGET_CLASSES}; "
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
            if box["class_name"] not in TARGET_CLASSES:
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


def build_duplicate_cases(records: List[dict]) -> Tuple[List[dict], List[dict]]:
    unique_by_source_name = defaultdict(dict)
    for record in records:
        unique_by_source_name[record["source_filename"].casefold()][record["image_id"]] = record

    cases = []
    issues = []
    for left_name, right_name in KNOWN_NEAR_DUPLICATE_PAIRS:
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
        pair_id = hashlib.sha256(
            f"{left['image_id']}|{right['image_id']}".encode("utf-8")
        ).hexdigest()[:20]
        cases.append({
            "pair_id": pair_id,
            "left": left,
            "right": right,
        })

    seen = {case["pair_id"] for case in cases}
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
                pair_id = hashlib.sha256(
                    f"{left['image_id']}|{right['image_id']}".encode("utf-8")
                ).hexdigest()[:20]
                if pair_id in seen:
                    continue
                seen.add(pair_id)
                cases.append({
                    "pair_id": pair_id,
                    "left": left,
                    "right": right,
                    "same_source_group": group_id,
                })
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


def prepare_review_workspace(version: str) -> Tuple[Path, dict]:
    directory, manifest_path, _annotation_path = sidecar_paths(version)
    expected = {
        "schema_version": 1,
        "review_version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_fingerprint": dataset_fingerprint(),
        "class_names": load_names(DATASET_ROOT / "data.yaml")[1],
        "review_scope": list(TARGET_CLASSES),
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
        if (
            manifest.get("schema_version") != expected["schema_version"]
            or manifest.get("review_version") != version
            or manifest.get("dataset_fingerprint") != expected["dataset_fingerprint"]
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


def append_event(version: str, reviewer: str, event: dict, duplicate: bool = False) -> dict:
    directory, _manifest = prepare_review_workspace(version)
    path = duplicate_sidecar_path(version) if duplicate else sidecar_paths(version)[2]
    latest = latest_events(path, "pair_id" if duplicate else "annotation_id")
    key_name = "pair_id" if duplicate else "annotation_id"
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


def _draw_boxes(image: Image.Image, record: dict, selected_line: Optional[int] = None) -> Image.Image:
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    width, height = image.size
    for box in record["boxes"]:
        x1 = (box["cx"] - box["width"] / 2) * width
        y1 = (box["cy"] - box["height"] / 2) * height
        x2 = (box["cx"] + box["width"] / 2) * width
        y2 = (box["cy"] + box["height"] / 2) * height
        color = BOX_COLORS.get(box["class_id"], "#ffcc00")
        line_width = 4 if box["line_number"] == selected_line else 2
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        label = f"{box['class_name']} [line {box['line_number']}]"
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
) -> bool:
    per_split_class = Counter(
        (item["record"]["split"], item["box"]["class_name"])
        for item in annotations
    )
    print(f"Source-mapped dataset images inspected: {len(records)}")
    print(f"Target annotation boxes: {len(annotations)}")
    for split in SPLITS:
        for class_name in TARGET_CLASSES:
            print(f"{split}/{class_name}: {per_split_class[(split, class_name)]}")
    print(f"Duplicate pairs resolved for human review: {len(cases)}")
    for case in cases:
        left, right = case["left"], case["right"]
        print(
            f"  {left['source_filename']} [{left['split']}] <-> "
            f"{right['source_filename']} [{right['split']}]"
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
        self.annotation_events = latest_events(
            sidecar_paths(version)[2], "annotation_id"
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
        root.geometry("1100x680")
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
            frame, anchor="w", justify="left", wraplength=1000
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
            text="Incorrect: Remove Annotation",
            command=lambda: self._save_annotation("remove"),
        ).pack(side="left", padx=4)
        ttk.Button(
            decisions,
            text="Uncertain",
            command=lambda: self._save_annotation("uncertain"),
        ).pack(side="left", padx=4)

    def _build_duplicate_tab(self):
        ttk = self.ttk
        frame = self.duplicate_tab
        self.duplicate_status = ttk.Label(frame, anchor="w")
        self.duplicate_status.pack(side="top", fill="x")
        self.duplicate_details = ttk.Label(
            frame, anchor="w", justify="left", wraplength=1000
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
        overlay = _draw_boxes(clean.copy(), record, box["line_number"])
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

    def render_annotation(self):
        if not self.annotations:
            self.annotation_status.configure(text="No target annotations found.")
            return
        item = self._current_annotation()
        self.pending_box = self.pending_boxes.get(item["annotation_id"])
        record, box = item["record"], item["box"]
        self._render_annotation_images()

        latest = self.annotation_events.get(item["annotation_id"])
        draft_status = " | Replacement box draft not yet saved" if self.pending_box else ""
        prior = (
            f"Latest decision: {latest['decision']} "
            f"(revision {latest['revision']}, reviewer {latest['reviewer']})"
            if latest else "Not yet reviewed"
        )
        coords = coordinates(box)
        self.annotation_status.configure(
            text=(
                f"Annotation {self.annotation_index + 1}/{len(self.annotations)} | "
                f"{prior}{draft_status}"
            )
        )
        self.annotation_details.configure(
            text=(
                f"Source: {record['source_filename']} | split: {record['split']} | "
                f"class: {box['class_name']} (ID {box['class_id']}) | "
                f"YOLO xywhn: {coords}\n"
                f"Source path: {relative_path(record['source_image'])}\n"
                f"Dataset image: {record['image_id']} | label: {relative_path(record['label_path'])}\n"
                "Drag on the overlay to draw a replacement box; original files remain unchanged."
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
        image_width, image_height = self._current_annotation()["record"]["width"], self._current_annotation()["record"]["height"]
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

    def _save_annotation(self, action: str):
        item = self._current_annotation()
        box = item["box"]
        if action == "replace" and not self.pending_box:
            self.annotation_feedback.configure(text="Draw a replacement box first.")
            return
        decision = "uncertain" if action == "uncertain" else (
            "correct" if action == "correct" else "incorrect"
        )
        resolution = {
            "correct": "keep",
            "uncertain": "undecided",
            "replace": "replace",
            "remove": "remove",
        }[action]
        event = {
            "schema_version": 1,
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
        self.duplicate_status.configure(
            text=f"Pair {self.duplicate_index + 1}/{len(self.cases)} | {status}"
        )
        self.duplicate_details.configure(
            text=(
                f"Left: {left['source_filename']} | {left['split']} | "
                f"{left['source_group']} | {left['image_id']}\n"
                f"Right: {right['source_filename']} | {right['split']} | "
                f"{right['source_group']} | {right['image_id']}\n"
                f"Source paths: {relative_path(left['source_image'])}  <->  "
                f"{relative_path(right['source_image'])}\n"
                f"SHA-256: {sha256_file(left['source_image'])}  <->  "
                f"{sha256_file(right['source_image'])}\n"
                "A hash difference does not establish whether these are separate scenes."
            )
        )
        self.duplicate_feedback.configure(text="")
        self.group_split.set(latest.get("group_split", "") if latest else "")

    def _save_duplicate(self, decision: str):
        case = self.cases[self.duplicate_index]
        left, right = case["left"], case["right"]
        group_split = self.group_split.get() if decision == "same_scene" else None
        if decision == "same_scene" and group_split not in SPLITS:
            self.duplicate_feedback.configure(
                text="Choose the destination split before confirming same scene."
            )
            return
        event = {
            "schema_version": 1,
            "pair_id": case["pair_id"],
            "decision": decision,
            "group_split": group_split,
            "left": {
                "image_id": left["image_id"],
                "source_filename": left["source_filename"],
                "source_path": relative_path(left["source_image"]),
                "source_group": left["source_group"],
                "split": left["split"],
                "sha256": left["source_sha256"],
            },
            "right": {
                "image_id": right["image_id"],
                "source_filename": right["source_filename"],
                "source_path": relative_path(right["source_image"]),
                "source_group": right["source_group"],
                "split": right["split"],
                "sha256": right["source_sha256"],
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
        description="Review all Broken End and Hole boxes without changing source files."
    )
    parser.add_argument("--version", default="v001", help="Versioned sidecar directory (default: v001).")
    parser.add_argument("--reviewer", help="Reviewer name, required to open the GUI.")
    parser.add_argument("--check", action="store_true", help="Run read-only preflight and exit.")
    args = parser.parse_args()

    if not VERSION_PATTERN.fullmatch(args.version):
        parser.error("--version must look like v001.")
    try:
        _config, _class_names, records, annotations, issues = discover_dataset()
        cases, pair_issues = build_duplicate_cases(records)
        if args.check:
            return 0 if print_check(records, annotations, cases, issues, pair_issues) else 2
        if not args.reviewer or not args.reviewer.strip():
            parser.error("--reviewer is required unless --check is used.")
        if issues or pair_issues:
            print_check(records, annotations, cases, issues, pair_issues)
            print("Resolve preflight issues before opening the reviewer.", file=sys.stderr)
            return 2
        review_directory = version_directory(args.version)
        if review_directory.exists():
            manifest_path = review_directory / "manifest.json"
            if not manifest_path.is_file():
                raise FileExistsError(
                    f"Refusing to use existing unrecognized review directory: {review_directory}"
                )
            prepare_review_workspace(args.version)

        import tkinter as tk

        root = tk.Tk()
        ReviewApplication(
            root, args.version, args.reviewer.strip(), records, annotations, cases
        )
        root.mainloop()
        return 0
    except Exception as error:
        print(f"Review workflow error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
