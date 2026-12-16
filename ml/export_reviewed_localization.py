"""Export an explicitly approved localization review into a new dataset version."""

import argparse
import json
import shutil
import sys
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from review_localization_dataset import (
    DATASET_ROOT,
    PROJECT_ROOT,
    REVIEW_ROOT,
    SPLITS,
    TARGET_CLASSES,
    VERSION_PATTERN,
    annotation_id,
    build_duplicate_cases,
    coordinates,
    dataset_fingerprint,
    discover_dataset,
    duplicate_sidecar_path,
    latest_events,
    relative_path,
    sidecar_paths,
    version_directory,
)


EXPORT_ROOT = PROJECT_ROOT / "datasets" / "versions"


class DisjointSet:
    def __init__(self, values):
        self.parent = {value: value for value in values}

    def find(self, value):
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left, right):
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def valid_box(box: dict) -> bool:
    values = (box["cx"], box["cy"], box["width"], box["height"])
    if not all(isinstance(value, (int, float)) for value in values):
        return False
    cx, cy, width, height = values
    if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
        return False
    epsilon = 1e-9
    return (
        cx - width / 2 >= -epsilon
        and cy - height / 2 >= -epsilon
        and cx + width / 2 <= 1 + epsilon
        and cy + height / 2 <= 1 + epsilon
    )


def validate_annotation_events(annotations: List[dict], events: Dict[str, dict]):
    errors = []
    annotation_by_id = {item["annotation_id"]: item for item in annotations}
    for item in annotations:
        event = events.get(item["annotation_id"])
        if event is None:
            errors.append(f"Unreviewed annotation: {item['annotation_id']} ({item['record']['image_id']})")
            continue
        box = item["box"]
        if (
            event.get("image_id") != item["record"]["image_id"]
            or event.get("label_path") != relative_path(item["record"]["label_path"])
            or event.get("source_path") != relative_path(item["record"]["source_image"])
            or event.get("source_filename") != item["record"]["source_filename"]
            or event.get("source_group") != item["record"]["source_group"]
            or event.get("split") != item["record"]["split"]
            or event.get("class_id") != box["class_id"]
            or event.get("class_name") != box["class_name"]
            or event.get("line_number") != box["line_number"]
            or event.get("original_coordinates") != coordinates(box)
            or event.get("image_sha256") != item["record"]["image_sha256"]
            or event.get("label_sha256") != item["record"]["label_sha256"]
            or event.get("source_sha256") != item["record"]["source_sha256"]
        ):
            errors.append(f"Stale or mismatched review event: {item['annotation_id']}")
            continue
        if not isinstance(event.get("reviewer"), str) or not event["reviewer"].strip():
            errors.append(f"Review event has no reviewer: {item['annotation_id']}")
            continue
        decision = event.get("decision")
        resolution = event.get("resolution")
        if decision == "uncertain":
            errors.append(f"Uncertain annotation remains: {item['annotation_id']}")
        elif decision == "correct":
            if resolution != "keep" or event.get("corrected_coordinates") is not None:
                errors.append(f"Invalid Correct event: {item['annotation_id']}")
        elif decision == "incorrect":
            if resolution == "replace":
                corrected = event.get("corrected_coordinates")
                if not isinstance(corrected, dict) or not valid_box(corrected):
                    errors.append(f"Invalid corrected box: {item['annotation_id']}")
            elif resolution == "remove":
                if event.get("corrected_coordinates") is not None:
                    errors.append(f"Remove event unexpectedly has a box: {item['annotation_id']}")
            else:
                errors.append(f"Incorrect annotation lacks replacement/removal: {item['annotation_id']}")
        else:
            errors.append(f"Invalid decision value for {item['annotation_id']}: {decision}")

    stale_ids = sorted(set(events) - set(annotation_by_id))
    for stale_id in stale_ids:
        errors.append(f"Sidecar annotation is not present in the current dataset: {stale_id}")
    return errors


def resolve_split_assignments(records: List[dict], cases: List[dict], duplicate_events: Dict[str, dict]):
    errors = []
    record_by_id = {record["image_id"]: record for record in records}
    sets = DisjointSet(record_by_id)
    source_members = defaultdict(list)
    for record in records:
        source_members[record["source_group"]].append(record["image_id"])
    for image_ids in source_members.values():
        for image_id in image_ids[1:]:
            sets.union(image_ids[0], image_id)

    requested_splits = defaultdict(set)
    for case in cases:
        event = duplicate_events.get(case["pair_id"])
        if event is None:
            errors.append(f"Unreviewed duplicate pair: {case['pair_id']}")
            continue
        left = case["left"]["image_id"]
        right = case["right"]["image_id"]
        if (
            event.get("left", {}).get("image_id") != left
            or event.get("right", {}).get("image_id") != right
        ):
            errors.append(f"Stale or mismatched duplicate decision: {case['pair_id']}")
            continue
        identity_mismatch = False
        for side, record in (("left", case["left"]), ("right", case["right"])):
            event_side = event.get(side, {})
            if (
                event_side.get("source_filename") != record["source_filename"]
                or event_side.get("source_group") != record["source_group"]
                or event_side.get("split") != record["split"]
                or event_side.get("source_path") != relative_path(record["source_image"])
                or event_side.get("sha256") != record["source_sha256"]
            ):
                identity_mismatch = True
        if identity_mismatch:
            errors.append(f"Stale source evidence for duplicate pair: {case['pair_id']}")
            continue
        if not isinstance(event.get("reviewer"), str) or not event["reviewer"].strip():
            errors.append(f"Duplicate decision has no reviewer: {case['pair_id']}")
            continue
        decision = event.get("decision")
        if decision == "uncertain":
            errors.append(f"Uncertain duplicate pair remains: {case['pair_id']}")
        elif decision == "same_scene":
            destination = event.get("group_split")
            if destination not in SPLITS:
                errors.append(f"Same-scene pair lacks a destination split: {case['pair_id']}")
            else:
                sets.union(left, right)
                requested_splits[left].add(destination)
                requested_splits[right].add(destination)
        elif decision != "different_scenes":
            errors.append(f"Invalid duplicate decision for {case['pair_id']}: {decision}")

    component_members = defaultdict(list)
    for image_id in record_by_id:
        component_members[sets.find(image_id)].append(image_id)

    assignments = {}
    for members in component_members.values():
        requested = set()
        for image_id in members:
            requested.update(requested_splits[image_id])
        existing = {record_by_id[image_id]["split"] for image_id in members}
        if len(requested) > 1:
            errors.append(
                f"Conflicting destination splits for related images {sorted(members)}: {sorted(requested)}"
            )
            continue
        if len(existing) > 1 and not requested:
            errors.append(
                f"Related source images cross splits without an approved grouping decision: {sorted(members)}"
            )
            continue
        destination = next(iter(requested)) if requested else next(iter(existing))
        for image_id in members:
            assignments[image_id] = destination

    if set(assignments) != set(record_by_id):
        errors.append("One or more images do not have a resolved split assignment.")
    return assignments, errors


def build_corrected_lines(
    record: dict,
    class_names: List[str],
    annotation_events: Dict[str, dict],
) -> Tuple[List[str], List[dict]]:
    source_lines = record["label_path"].read_text(encoding="utf-8-sig").splitlines()
    boxes_by_line = {box["line_number"]: box for box in record["boxes"]}
    output_lines = []
    output_boxes = []

    for line_number, raw_line in enumerate(source_lines, start=1):
        if not raw_line.strip():
            continue
        box = boxes_by_line.get(line_number)
        if box is None:
            raise ValueError(f"Could not map source label line {line_number}: {record['label_path']}")
        if box["class_name"] in TARGET_CLASSES:
            event = annotation_events[annotation_id(record["image_id"], box)]
            if event["decision"] == "incorrect" and event["resolution"] == "remove":
                continue
            if event["decision"] == "incorrect" and event["resolution"] == "replace":
                corrected = event["corrected_coordinates"]
                output_line = (
                    f"{box['class_id']} {corrected['cx']:.12g} {corrected['cy']:.12g} "
                    f"{corrected['width']:.12g} {corrected['height']:.12g}"
                )
                output_lines.append(output_line)
                output_boxes.append({
                    "class_id": box["class_id"],
                    "class_name": box["class_name"],
                    **{key: float(corrected[key]) for key in ("cx", "cy", "width", "height")},
                })
                continue
        output_lines.append(raw_line.strip())
        output_boxes.append({
            "class_id": box["class_id"],
            "class_name": box["class_name"],
            **coordinates(box),
        })

    if not output_lines:
        raise ValueError(
            f"All annotations would be removed from {record['image_id']}; "
            "it cannot be exported as defect-free without a separately verified normal-fabric decision."
        )
    for box in output_boxes:
        if not valid_box(box):
            raise ValueError(
                f"Invalid or out-of-image box remains in {record['image_id']}: {box}"
            )
        if not 0 <= box["class_id"] < len(class_names):
            raise ValueError(f"Invalid class ID in {record['image_id']}: {box['class_id']}")
    return output_lines, output_boxes


def output_image_name(record: dict) -> str:
    import hashlib

    digest = hashlib.sha256(record["image_id"].encode("utf-8")).hexdigest()[:10]
    return f"{Path(record['image_id']).stem}__{digest}{record['image_path'].suffix.lower()}"


def build_export_plan(records, class_names, annotation_events, assignments):
    planned = []
    for record in records:
        lines, boxes = build_corrected_lines(record, class_names, annotation_events)
        split = assignments[record["image_id"]]
        output_name = output_image_name(record)
        planned.append({
            **record,
            "output_split": split,
            "output_name": output_name,
            "output_image": f"images/{split}/{output_name}",
            "output_label": f"labels/{split}/{Path(output_name).with_suffix('.txt').name}",
            "output_lines": lines,
            "output_boxes": boxes,
        })
    return planned


def validate_export_plan(planned: List[dict], class_names: List[str]) -> List[str]:
    errors = []
    image_counts = Counter(item["output_split"] for item in planned)
    if any(image_counts[split] == 0 for split in SPLITS):
        errors.append(f"At least one output split is empty: {dict(image_counts)}")
    output_paths = [item["output_image"].casefold() for item in planned]
    if len(output_paths) != len(set(output_paths)):
        errors.append("Output image filename collision detected.")

    group_splits = defaultdict(set)
    for item in planned:
        group_splits[item["source_group"]].add(item["output_split"])
    for group_id, split_names in group_splits.items():
        if len(split_names) > 1:
            errors.append(f"Source group crosses output splits: {group_id} => {sorted(split_names)}")

    for item in planned:
        for box in item["output_boxes"]:
            if not valid_box(box):
                errors.append(f"Invalid output box in {item['image_id']}: {box}")
            if box["class_name"] != class_names[box["class_id"]]:
                errors.append(f"Class mapping changed for {item['image_id']}: {box}")
    return errors


def summarize(
    planned: List[dict],
    class_names: List[str],
    annotation_events: Dict[str, dict],
    duplicate_events: Dict[str, dict],
) -> dict:
    report = {
        "image_count": len(planned),
        "normal_image_count": 0,
        "splits": {},
        "classes": {},
        "reviewed_annotation_counts": {},
        "confirmed_corrections": sum(
            event.get("decision") == "incorrect"
            and event.get("resolution") == "replace"
            and event.get("corrected_coordinates") != event.get("original_coordinates")
            for event in annotation_events.values()
        ),
        "removed_annotations": sum(
            event.get("decision") == "incorrect" and event.get("resolution") == "remove"
            for event in annotation_events.values()
        ),
        "uncertain_annotations_remaining": sum(
            event.get("decision") == "uncertain" for event in annotation_events.values()
        ),
        "correct_annotations": sum(
            event.get("decision") == "correct" for event in annotation_events.values()
        ),
        "duplicate_decisions": dict(Counter(
            event.get("decision", "invalid") for event in duplicate_events.values()
        )),
    }
    for split in SPLITS:
        split_items = [item for item in planned if item["output_split"] == split]
        report["splits"][split] = {
            "images": len(split_items),
            "boxes": sum(len(item["output_boxes"]) for item in split_items),
        }
    for class_id, class_name in enumerate(class_names):
        boxes = [
            box
            for item in planned
            for box in item["output_boxes"]
            if box["class_id"] == class_id
        ]
        images = {
            item["image_id"]
            for item in planned
            if any(box["class_id"] == class_id for box in item["output_boxes"])
        }
        by_split = {}
        for split in SPLITS:
            split_items = [item for item in planned if item["output_split"] == split]
            split_boxes = [
                box
                for item in split_items
                for box in item["output_boxes"]
                if box["class_id"] == class_id
            ]
            split_class_images = {
                item["image_id"]
                for item in split_items
                if any(box["class_id"] == class_id for box in item["output_boxes"])
            }
            by_split[split] = {
                "images": len(split_class_images),
                "boxes": len(split_boxes),
            }
        report["classes"][class_name] = {
            "class_id": class_id,
            "images": len(images),
            "boxes": len(boxes),
            "by_split": by_split,
        }
    report["reviewed_annotation_counts"] = {
        class_name: sum(
            event.get("class_name") == class_name
            for event in annotation_events.values()
        )
        for class_name in TARGET_CLASSES
    }
    return report


def write_exclusive_json(path: Path, value: dict):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False)
        file.write("\n")


def perform_export(
    destination: Path,
    review_version: str,
    planned: List[dict],
    class_names: List[str],
    report: dict,
):
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset version: {destination}")
    staging = destination.with_name(
        f"{destination.name}.staging-{uuid.uuid4().hex}"
    )
    staging.mkdir(parents=True, exist_ok=False)
    try:
        for item in planned:
            image_target = staging / Path(item["output_image"])
            label_target = staging / Path(item["output_label"])
            image_target.parent.mkdir(parents=True, exist_ok=True)
            label_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item["image_path"], image_target)
            with label_target.open("x", encoding="utf-8") as file:
                file.write("\n".join(item["output_lines"]) + "\n")

        data_config = {
            "path": ".",
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(class_names),
            "names": class_names,
        }
        with (staging / "data.yaml").open("x", encoding="utf-8") as file:
            yaml.safe_dump(data_config, file, sort_keys=False, allow_unicode=True)

        source_groups = {
            item["output_image"]: item["source_group"]
            for item in planned
        }
        write_exclusive_json(staging / "source_groups.json", source_groups)

        split_manifest = {
            item["image_id"]: {
                "source_group": item["source_group"],
                "original_split": item["split"],
                "output_split": item["output_split"],
                "source_image": relative_path(item["source_image"]),
                "image_sha256": item["image_sha256"],
                "label_sha256": item["label_sha256"],
                "source_sha256": item["source_sha256"],
                "output_image": item["output_image"],
            }
            for item in planned
        }
        write_exclusive_json(staging / "split_manifest.json", split_manifest)
        write_exclusive_json(staging / "dataset_report.json", report)

        review_dir = version_directory(review_version)
        for source_name, target_name in (
            ("annotation_decisions.jsonl", "annotation_decision_history.jsonl"),
            ("duplicate_decisions.jsonl", "duplicate_decision_history.jsonl"),
            ("manifest.json", "review_manifest.json"),
            ("source_inventory.csv", "source_inventory.csv"),
        ):
            source = review_dir / source_name
            if source.is_file():
                shutil.copy2(source, staging / target_name)

        staging.rename(destination)
    except Exception as error:
        raise RuntimeError(
            f"Export did not finalize; inspect the preserved staging directory {staging}: {error}"
        ) from error


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a separate dataset version from completed human review sidecars."
    )
    parser.add_argument("--review-version", default="v001")
    parser.add_argument("--export-version", default="v001")
    parser.add_argument("--dry-run", action="store_true", help="Validate and summarize without writing.")
    parser.add_argument(
        "--approve-export",
        action="store_true",
        help="Required for any write; use only after separate human export approval.",
    )
    args = parser.parse_args()
    if not args.dry_run and not args.approve_export:
        parser.error("Actual export requires --approve-export after explicit human approval.")
    if not VERSION_PATTERN.fullmatch(args.export_version):
        parser.error("--export-version must look like v001.")

    try:
        review_directory = version_directory(args.review_version)
        manifest_path = review_directory / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Review manifest not found: {manifest_path}")
        _config, class_names, records, annotations, issues = discover_dataset()
        review_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            review_manifest.get("schema_version") != 1
            or review_manifest.get("review_version") != args.review_version
            or review_manifest.get("dataset_fingerprint") != dataset_fingerprint()
            or review_manifest.get("class_names") != class_names
            or review_manifest.get("review_scope") != list(TARGET_CLASSES)
        ):
            raise ValueError("Review manifest is stale or does not match the current dataset.")
        if issues:
            raise ValueError(
                "Dataset preflight has issues; resolve them before export: "
                + json.dumps(issues[:20], ensure_ascii=False)
            )
        cases, pair_issues = build_duplicate_cases(records)
        if pair_issues:
            raise ValueError(
                "Duplicate pair preflight failed: "
                + json.dumps(pair_issues, ensure_ascii=False)
            )

        annotation_event_path = review_directory / "annotation_decisions.jsonl"
        duplicate_event_path = duplicate_sidecar_path(args.review_version)
        annotation_events = latest_events(annotation_event_path, "annotation_id")
        duplicate_events = latest_events(duplicate_event_path, "pair_id")
        annotation_errors = validate_annotation_events(annotations, annotation_events)
        assignments, split_errors = resolve_split_assignments(records, cases, duplicate_events)
        if annotation_errors or split_errors:
            problems = annotation_errors + split_errors
            raise ValueError(
                "Review is incomplete or inconsistent:\n" + "\n".join(problems[:50])
            )

        planned = build_export_plan(records, class_names, annotation_events, assignments)
        plan_errors = validate_export_plan(planned, class_names)
        if plan_errors:
            raise ValueError("Export validation failed:\n" + "\n".join(plan_errors[:50]))

        report = summarize(planned, class_names, annotation_events, duplicate_events)
        report.update({
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "review_version": args.review_version,
            "export_version": args.export_version,
            "source_dataset": relative_path(DATASET_ROOT),
            "class_names": class_names,
            "annotation_reviewed": len(annotations),
            "duplicate_pairs_reviewed": len(cases),
            "normal_source_inventory": review_manifest.get("normal_source_inventory", []),
        })
        destination = EXPORT_ROOT / f"localization-reviewed-{args.export_version}"
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite existing dataset version: {destination}")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"Output target: {destination}")
        if args.dry_run:
            print("Dry run only; no dataset files were written.")
            return 0

        perform_export(destination, args.review_version, planned, class_names, report)
        print(f"Dataset version exported: {destination}")
        return 0
    except Exception as error:
        print(f"Export blocked: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
