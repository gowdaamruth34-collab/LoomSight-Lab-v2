
"""
LoomSight Lab — Three-Class Fabric Defect Localization Training

Classes:
    0: broken_end
    1: hole
    2: oil_spot

Uses the LoomSight localization dataset:
    datasets/localization/data.yaml

Expected structure:
    datasets/localization/
        images/
            train/
            val/
            test/
        labels/
            train/
            val/
            test/

Important:
    - Requires a complete, explicitly approved reviewed-dataset export.
    - Does not inspect or evaluate the independent test split.
    - Writes only a unique candidate checkpoint and provenance manifest.
    - Never exports or replaces an active model.
"""

import argparse
import hashlib
import json
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

EXPECTED_CLASSES = [
    "broken_end",
    "hole",
    "oil_spot",
]

CLASS_ALIASES = {
    "broken_end": "broken_end",
    "broken end": "broken_end",
    "broken-end": "broken_end",
    "hole": "hole",
    "oil_spot": "oil_spot",
    "oil spot": "oil_spot",
    "oil-spot": "oil_spot",
}


def normalize_class_name(name):
    normalized = str(name).strip().lower()
    normalized = normalized.replace("-", "_")
    normalized = normalized.replace(" ", "_")
    return normalized


def get_label_directory(image_dir):
    """
    Supports both common YOLO directory layouts.

    Layout A:
        images/train
        labels/train

    Layout B:
        train/images
        train/labels
    """

    image_dir = image_dir.resolve()

    if image_dir.parent.name.lower() == "images":
        return image_dir.parent.parent / "labels" / image_dir.name

    if image_dir.name.lower() == "images":
        return image_dir.parent / "labels"

    raise ValueError(
        "Cannot determine YOLO label directory for: "
        f"{image_dir}"
    )


def load_dataset_yaml(data_yaml):
    data_yaml = data_yaml.resolve()

    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {data_yaml}"
        )

    with data_yaml.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid dataset YAML format.")

    if "path" in config:
        dataset_root = Path(config["path"])

        if not dataset_root.is_absolute():
            dataset_root = data_yaml.parent / dataset_root
    else:
        dataset_root = data_yaml.parent

    dataset_root = dataset_root.resolve()

    raw_names = config.get("names")

    if isinstance(raw_names, dict):
        names = [
            str(raw_names[index])
            for index in range(len(raw_names))
        ]
    elif isinstance(raw_names, list):
        names = [str(name) for name in raw_names]
    else:
        raise ValueError(
            "Dataset YAML must contain a names list or mapping."
        )

    normalized_names = [
        normalize_class_name(name)
        for name in names
    ]

    if config.get("nc") != len(names):
        raise ValueError(
            f"YAML nc={config.get('nc')} does not match "
            f"the number of class names ({len(names)})."
        )

    if normalized_names != EXPECTED_CLASSES:
        raise ValueError(
            "\nIncorrect localization classes or class order.\n"
            f"Expected: {EXPECTED_CLASSES}\n"
            f"Received: {normalized_names}\n"
            "Use the correct three-class LoomSight dataset YAML."
        )

    return config, dataset_root, names


def resolve_split_directory(config, dataset_root, split):
    split_value = config.get(split)

    if not split_value:
        raise ValueError(
            f"Dataset YAML is missing the '{split}' split."
        )

    split_path = Path(split_value)

    if not split_path.is_absolute():
        split_path = dataset_root / split_path

    return split_path.resolve()


def verify_split(split, image_dir, expected_classes):
    label_dir = get_label_directory(image_dir)

    if not image_dir.exists():
        raise FileNotFoundError(
            f"{split}: image directory does not exist: {image_dir}"
        )

    if not label_dir.exists():
        raise FileNotFoundError(
            f"{split}: label directory does not exist: {label_dir}"
        )

    images = sorted(
        path
        for path in image_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:
        raise ValueError(
            f"{split}: no supported images found in {image_dir}"
        )

    label_files = {
        path.stem: path
        for path in label_dir.rglob("*.txt")
    }

    class_counts = Counter()
    total_boxes = 0
    empty_labels = 0
    invalid_labels = []

    for image_path in images:
        relative_image = image_path.relative_to(image_dir)

        label_path = (
            label_dir
            / relative_image.parent
            / f"{image_path.stem}.txt"
        )

        if not label_path.exists():
            invalid_labels.append(
                f"{relative_image}: missing label file"
            )
            continue

        content = label_path.read_text(
            encoding="utf-8"
        ).strip()

        if not content:
            empty_labels += 1
            continue

        for line_number, line in enumerate(
            content.splitlines(),
            start=1,
        ):
            parts = line.split()

            if len(parts) != 5:
                invalid_labels.append(
                    f"{label_path}:{line_number}: "
                    "expected 5 YOLO values"
                )
                continue

            try:
                class_id_float = float(parts[0])
                coordinates = [
                    float(value)
                    for value in parts[1:]
                ]
            except ValueError:
                invalid_labels.append(
                    f"{label_path}:{line_number}: "
                    "non-numeric annotation"
                )
                continue

            if not class_id_float.is_integer():
                invalid_labels.append(
                    f"{label_path}:{line_number}: "
                    "class ID must be an integer"
                )
                continue

            class_id = int(class_id_float)

            if not 0 <= class_id < expected_classes:
                invalid_labels.append(
                    f"{label_path}:{line_number}: "
                    f"class ID {class_id} is outside "
                    f"0 to {expected_classes - 1}"
                )
                continue

            x_center, y_center, width, height = coordinates

            if not all(
                0.0 <= value <= 1.0
                for value in coordinates
            ):
                invalid_labels.append(
                    f"{label_path}:{line_number}: "
                    "coordinates must be normalized between 0 and 1"
                )
                continue

            if width <= 0 or height <= 0:
                invalid_labels.append(
                    f"{label_path}:{line_number}: "
                    "bounding-box width and height must be positive"
                )
                continue

            if (
                x_center - width / 2 < 0
                or x_center + width / 2 > 1
                or y_center - height / 2 < 0
                or y_center + height / 2 > 1
            ):
                invalid_labels.append(
                    f"{label_path}:{line_number}: "
                    "bounding box extends outside the image"
                )
                continue

            class_counts[class_id] += 1
            total_boxes += 1

    print(f"\n[{split.upper()} DATASET]")
    print("Images:", len(images))
    print("Label files:", len(list(label_dir.rglob("*.txt"))))
    print("Empty label files:", empty_labels)
    print("Bounding boxes:", total_boxes)

    for class_id, class_name in enumerate(EXPECTED_CLASSES):
        print(
            f"  {class_name}: "
            f"{class_counts[class_id]} boxes"
        )

    if invalid_labels:
        print("\n[DATASET ERRORS]")

        for error in invalid_labels[:20]:
            print(" -", error)

        if len(invalid_labels) > 20:
            print(
                f" ... and {len(invalid_labels) - 20} more errors"
            )

        raise ValueError(
            f"{split}: dataset contains "
            f"{len(invalid_labels)} annotation errors."
        )

    return {
        "images": len(images),
        "boxes": total_boxes,
        "empty_labels": empty_labels,
        "class_counts": class_counts,
    }


def verify_dataset(data_yaml, splits=("train", "val")):
    print("\n========================================")
    print(" LOOMSIGHT THREE-CLASS DATASET CHECK")
    print("========================================")

    config, dataset_root, names = load_dataset_yaml(
        data_yaml
    )

    print("\nDataset:", dataset_root)
    print("Classes:", names)

    split_results = {}

    for split in splits:
        image_dir = resolve_split_directory(
            config,
            dataset_root,
            split,
        )

        split_results[split] = verify_split(
            split,
            image_dir,
            len(EXPECTED_CLASSES),
        )

    print("\n[CLASS COVERAGE CHECK]")

    for split in ["train", "val"]:
        counts = split_results[split]["class_counts"]

        missing_classes = [
            EXPECTED_CLASSES[class_id]
            for class_id in range(len(EXPECTED_CLASSES))
            if counts[class_id] == 0
        ]

        if missing_classes:
            raise ValueError(
                f"\nCannot train reliably: {split} is missing "
                f"bounding-box annotations for: "
                f"{missing_classes}\n"
                "Add genuine annotations for these classes "
                "before training."
            )

    print("\nTraining/validation structural verification passed.")

    return split_results


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_latest_history(path, key_name):
    latest = {}
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid provenance event at {path}:{line_number}: {error}") from error
            if not isinstance(event, dict):
                raise ValueError(f"Invalid provenance event at {path}:{line_number}: expected object")
            key = event.get(key_name)
            if not isinstance(key, str) or not key:
                raise ValueError(f"Provenance event in {path} is missing {key_name}.")
            latest[key] = event
    return latest


def validate_reviewed_export(data_yaml):
    dataset_root = data_yaml.resolve().parent
    required_files = {
        "report": dataset_root / "dataset_report.json",
        "split_manifest": dataset_root / "split_manifest.json",
        "review_manifest": dataset_root / "review_manifest.json",
    }
    missing = [str(path) for path in required_files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Training requires a reviewed dataset export. Missing provenance files: "
            + ", ".join(missing)
        )

    report = json.loads(required_files["report"].read_text(encoding="utf-8"))
    split_manifest = json.loads(
        required_files["split_manifest"].read_text(encoding="utf-8")
    )
    review_manifest = json.loads(
        required_files["review_manifest"].read_text(encoding="utf-8")
    )

    if not isinstance(report, dict) or report.get("schema_version") not in (1, 2):
        raise ValueError("Reviewed dataset report is missing or has an unsupported schema.")
    if not isinstance(split_manifest, dict) or not split_manifest:
        raise ValueError("Reviewed dataset split manifest is empty or invalid.")
    if not isinstance(review_manifest, dict):
        raise ValueError("Copied review manifest is invalid.")

    review_scope = review_manifest.get("review_scope")
    supported_scopes = (["broken_end", "hole"], EXPECTED_CLASSES)
    if review_scope not in supported_scopes:
        raise ValueError(
            f"Unsupported review_scope in review manifest: {review_scope}; expected one of {supported_scopes}."
        )
    if report.get("class_names") != EXPECTED_CLASSES:
        raise ValueError("Reviewed dataset class names or ordering do not match LoomSight.")
    if (
        review_manifest.get("review_version") != report.get("review_version")
        or review_manifest.get("class_names") != EXPECTED_CLASSES
        or not review_manifest.get("dataset_fingerprint")
    ):
        raise ValueError("Review manifest does not prove complete review of this source dataset.")
    if report.get("uncertain_annotations_remaining", 0) != 0:
        raise ValueError("Reviewed export still has uncertain annotations remaining.")
    if report.get("uncertain_added_annotations_remaining", 0) != 0:
        raise ValueError("Reviewed export still has uncertain added annotations remaining.")

    reviewed_counts = report.get("reviewed_annotation_counts", {})
    if not isinstance(reviewed_counts, dict) or set(reviewed_counts) != set(review_scope):
        raise ValueError(
            f"Reviewed annotation counts must cover review_scope {review_scope}; found {reviewed_counts}."
        )
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in reviewed_counts.values()
    ):
        raise ValueError(
            f"Reviewed annotation counts must be positive integers for {review_scope}; found {reviewed_counts}."
        )
    if report.get("annotation_reviewed") != sum(reviewed_counts.values()):
        raise ValueError("Reviewed annotation total does not match reviewed_annotation_counts.")

    if review_scope == ["broken_end", "hole"] and report.get("review_version") == "v001":
        if reviewed_counts != {"broken_end": 665, "hole": 689}:
            raise ValueError(
                "Legacy v001 export must account for all Broken End and Hole annotations "
                f"({{'broken_end': 665, 'hole': 689}}); found {reviewed_counts}."
            )
        if report.get("duplicate_pairs_reviewed") != 3:
            raise ValueError("All three known cross-split duplicate pairs must be reviewed in v001.")

    annotation_history_path = dataset_root / "annotation_decision_history.jsonl"
    if annotation_history_path.is_file():
        annotation_history = _read_latest_history(annotation_history_path, "annotation_id")
        if len(annotation_history) != report.get("annotation_reviewed"):
            raise ValueError(
                "Annotation decision history count does not match annotation_reviewed."
            )
        for aid, event in annotation_history.items():
            if not isinstance(event.get("reviewer"), str) or not event["reviewer"].strip():
                raise ValueError(f"Annotation history event lacks reviewer: {aid}")
            if event.get("decision") == "uncertain":
                raise ValueError(f"Annotation history contains uncertain decision: {aid}")
            cid = event.get("corrected_class_id")
            cname = event.get("corrected_class_name")
            if cid is not None or cname is not None:
                if (
                    isinstance(cid, bool)
                    or not isinstance(cid, int)
                    or not 0 <= cid < len(EXPECTED_CLASSES)
                    or EXPECTED_CLASSES[cid] != cname
                ):
                    raise ValueError(f"Annotation history has invalid class reassignment: {aid}")

    added_history_path = dataset_root / "added_annotation_history.jsonl"
    expected_added = report.get("added_annotations", 0)
    if expected_added:
        if not added_history_path.is_file():
            raise FileNotFoundError(
                f"Reviewed report lists {expected_added} added annotations, but missing {added_history_path}."
            )
    if added_history_path.is_file():
        added_history = _read_latest_history(added_history_path, "added_annotation_id")
        active_added = 0
        for added_id, event in added_history.items():
            if not isinstance(event.get("reviewer"), str) or not event["reviewer"].strip():
                raise ValueError(f"Added annotation history lacks reviewer: {added_id}")
            decision = event.get("decision")
            if decision == "uncertain":
                raise ValueError(f"Added annotation history contains uncertain decision: {added_id}")
            if decision == "add":
                cid = event.get("class_id")
                cname = event.get("class_name")
                coords = event.get("coordinates") or {}
                if (
                    isinstance(cid, bool)
                    or not isinstance(cid, int)
                    or not 0 <= cid < len(EXPECTED_CLASSES)
                    or EXPECTED_CLASSES[cid] != cname
                    or cname not in review_scope
                ):
                    raise ValueError(f"Added annotation history has invalid class: {added_id}")
                if not all(
                    isinstance(coords.get(k), (int, float))
                    and not isinstance(coords.get(k), bool)
                    for k in ("cx", "cy", "width", "height")
                ):
                    raise ValueError(f"Added annotation history has invalid coordinates: {added_id}")
                active_added += 1
        if active_added != expected_added:
            raise ValueError(
                f"Active added annotations ({active_added}) do not match dataset_report.json ({expected_added})."
            )

    duplicate_history_path = dataset_root / "duplicate_decision_history.jsonl"
    if duplicate_history_path.is_file():
        duplicate_history = _read_latest_history(duplicate_history_path, "pair_id")
        if len(duplicate_history) != report.get("duplicate_pairs_reviewed"):
            raise ValueError(
                "Duplicate decision history count does not match duplicate_pairs_reviewed."
            )
        for pair_id, event in duplicate_history.items():
            if not isinstance(event.get("reviewer"), str) or not event["reviewer"].strip():
                raise ValueError(f"Duplicate history event lacks reviewer: {pair_id}")
            if event.get("decision") == "uncertain":
                raise ValueError(f"Duplicate history contains uncertain decision: {pair_id}")
            if event.get("decision") == "different_scenes" and event.get("exact_sha256"):
                raise ValueError(f"Exact SHA-256 duplicate pair marked different_scenes: {pair_id}")

    source_group_splits = {}
    image_sha_splits = {}
    source_sha_splits = {}
    for image_id, item in split_manifest.items():
        if not isinstance(item, dict):
            raise ValueError(f"Invalid split-manifest entry: {image_id}")
        source_group = item.get("source_group")
        split = item.get("output_split")
        if not source_group or split not in {"train", "val", "test"}:
            raise ValueError(f"Missing source identity or invalid split for {image_id}.")
        source_group_splits.setdefault(source_group, set()).add(split)
        if item.get("image_sha256"):
            image_sha_splits.setdefault(item["image_sha256"], set()).add(split)
        if item.get("source_sha256"):
            source_sha_splits.setdefault(item["source_sha256"], set()).add(split)

    crossing_groups = {
        group: sorted(splits)
        for group, splits in source_group_splits.items()
        if len(splits) != 1
    }
    if crossing_groups:
        raise ValueError(
            "Reviewed dataset contains source groups crossing splits: "
            + json.dumps(crossing_groups, ensure_ascii=False)
        )
    crossing_image_sha = {
        sha: sorted(splits)
        for sha, splits in image_sha_splits.items()
        if len(splits) != 1
    }
    if crossing_image_sha:
        raise ValueError(
            "Reviewed dataset contains identical image SHA-256 crossing splits: "
            + json.dumps(crossing_image_sha, ensure_ascii=False)
        )
    crossing_source_sha = {
        sha: sorted(splits)
        for sha, splits in source_sha_splits.items()
        if len(splits) != 1
    }
    if crossing_source_sha:
        raise ValueError(
            "Reviewed dataset contains identical source SHA-256 crossing splits: "
            + json.dumps(crossing_source_sha, ensure_ascii=False)
        )
    if len(split_manifest) != report.get("image_count"):
        raise ValueError("Image count in split manifest does not match the dataset report.")

    return report, required_files


def fingerprint_dataset(data_yaml, provenance_files):
    root = data_yaml.resolve().parent
    included = {data_yaml.resolve(), *(path.resolve() for path in provenance_files.values())}
    for path in root.rglob("*"):
        if path.is_file() and (
            path.suffix.lower() in IMAGE_EXTENSIONS
            or path.suffix.lower() == ".txt"
        ):
            included.add(path.resolve())

    digest = hashlib.sha256()
    for path in sorted(included):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def validate_augmentation_params(mosaic, scale, close_mosaic=0):
    if isinstance(mosaic, bool) or not isinstance(mosaic, (int, float)) or not 0.0 <= float(mosaic) <= 1.0:
        raise ValueError(f"--mosaic must be between 0 and 1; received {mosaic!r}")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not 0.0 <= float(scale) <= 1.0:
        raise ValueError(f"--scale must be between 0 and 1; received {scale!r}")
    if isinstance(close_mosaic, bool) or not isinstance(close_mosaic, int) or close_mosaic < 0:
        raise ValueError(f"--close-mosaic must be a non-negative integer; received {close_mosaic!r}")
    return float(mosaic), float(scale), int(close_mosaic)


def train_localizer(
    data_yaml,
    epochs,
    img_size,
    batch,
    workers,
    seed,
    approve_reviewed_dataset,
    mosaic=0.0,
    scale=0.2,
    close_mosaic=0,
):
    mosaic, scale, close_mosaic = validate_augmentation_params(
        mosaic, scale, close_mosaic
    )

    from ultralytics import YOLO

    data_yaml = data_yaml.resolve()

    if not approve_reviewed_dataset:
        raise PermissionError(
            "Training is disabled until the reviewed dataset export is explicitly approved. "
            "Pass --approve-reviewed-dataset only after completing and approving human review."
        )
    dataset_report, provenance_files = validate_reviewed_export(data_yaml)
    split_results = verify_dataset(data_yaml, splits=("train", "val"))
    dataset_fingerprint = fingerprint_dataset(data_yaml, {
        **provenance_files,
        "data_yaml": data_yaml,
    })

    print("\n========================================")
    print(" STARTING LOOMSIGHT CANDIDATE YOLO TRAINING")
    print("========================================")

    print("Device: CPU")
    print("Epochs:", epochs)
    print("Image size:", img_size)
    print("Batch:", batch)
    print("Workers:", workers)
    print("Seed:", seed)
    print("Mosaic:", mosaic)
    print("Scale:", scale)
    print("Close mosaic:", close_mosaic)

    # Do not use the old BDFD9 nine-class checkpoint.
    # It has incompatible class meanings and ordering.
    print("\nLoading pretrained YOLOv8n weights...")

    run_name = (
        "loomsight_candidate_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid.uuid4().hex[:8]
    )
    checkpoint_root = Path("ml/checkpoints").resolve()
    run_dir = checkpoint_root / run_name
    if run_dir.exists():
        raise FileExistsError(f"Candidate run directory already exists: {run_dir}")

    model = YOLO("yolov8n.pt")

    print("\n[Training]")

    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=img_size,
        batch=batch,
        workers=workers,
        seed=seed,
        device="cpu",
        patience=10,
        cache=False,
        amp=False,
        mosaic=mosaic,
        scale=scale,
        close_mosaic=close_mosaic,
        project=str(checkpoint_root),
        name=run_name,
        exist_ok=False,
        plots=True,
        pretrained=True,
    )

    best_pt = Path(model.trainer.best)

    if not best_pt.exists():
        raise FileNotFoundError(
            "Training did not produce best.pt."
        )

    print("\nBest checkpoint:", best_pt)

    best_model = YOLO(str(best_pt))

    model_names = (
        list(best_model.names.values())
        if isinstance(best_model.names, dict)
        else list(best_model.names)
    )

    normalized_model_names = [
        normalize_class_name(name)
        for name in model_names
    ]

    if normalized_model_names != EXPECTED_CLASSES:
        raise ValueError(
            "Trained model class order does not match LoomSight.\n"
            f"Expected: {EXPECTED_CLASSES}\n"
            f"Received: {normalized_model_names}"
        )

    print("\n[Validation evaluation]")
    val_metrics = best_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=img_size,
        batch=batch,
        workers=workers,
        device="cpu",
        plots=True,
        project=str(run_dir),
        name="validation",
        exist_ok=False,
    )

    metadata = {
        "schemaVersion": 1,
        "candidateOnly": True,
        "architecture": "YOLOv8n",
        "dataset": str(data_yaml),
        "datasetFingerprint": dataset_fingerprint,
        "sourceDatasetFingerprint": (
            json.loads(
                provenance_files["review_manifest"].read_text(encoding="utf-8")
            )["dataset_fingerprint"]
        ),
        "datasetExportVersion": dataset_report.get("export_version"),
        "reviewVersion": dataset_report.get("review_version"),
        "classes": EXPECTED_CLASSES,
        "inputSize": [img_size, img_size],
        "training": {
            "imgsz": img_size,
            "mosaic": mosaic,
            "scale": scale,
            "close_mosaic": close_mosaic,
            "epochs": epochs,
            "batch": batch,
            "workers": workers,
            "seed": seed,
            "device": "cpu",
            "patience": 10,
        },
        "validationMetrics": {
            "mAP50": round(float(val_metrics.box.map50), 4),
            "mAP50_95": round(float(val_metrics.box.map), 4),
        },
        "independentTestEvaluation": "Not run; held out for a separate approved evaluation.",
        "datasetCounts": {
            split: {
                "images": result["images"],
                "boxes": result["boxes"],
                "emptyLabels": result["empty_labels"],
                "classCounts": {
                    EXPECTED_CLASSES[class_id]: int(
                        result["class_counts"][class_id]
                    )
                    for class_id in range(
                        len(EXPECTED_CLASSES)
                    )
                },
            }
            for split, result in split_results.items()
        },
        "candidateCheckpoint": {
            "path": str(best_pt.resolve()),
            "sha256": sha256_file(best_pt),
        },
    }
    metadata_path = run_dir / "candidate_training_manifest.json"
    with metadata_path.open("x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")

    print("\n========================================")
    print(" CANDIDATE TRAINING COMPLETED")
    print("========================================")

    print("Candidate checkpoint:", best_pt)
    print("Metadata:", metadata_path)
    print("Active model promotion: NOT performed")

    print(
        "\nImportant: This candidate has not been evaluated on the independent test split "
        "or promoted to the application. Successful training and validation do not prove "
        "real-world detection accuracy."
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Train LoomSight's three-class fabric "
            "defect localization model."
        )
    )

    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="data.yaml inside a completed reviewed dataset version",
    )

    parser.add_argument(
        "--approve-reviewed-dataset",
        action="store_true",
        help="Explicitly confirm human review and export approval before training.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Training/validation input resolution (default: 640 to preserve thin broken_end features above stride-8).",
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--mosaic",
        type=float,
        default=0.0,
        help="Mosaic augmentation probability in [0, 1] (default: 0.0 to avoid shrinking thin defects).",
    )

    parser.add_argument(
        "--scale",
        type=float,
        default=0.2,
        help="Scale augmentation gain in [0, 1] (default: 0.2 to limit aggressive downscaling of thin threads).",
    )

    parser.add_argument(
        "--close-mosaic",
        type=int,
        default=0,
        help="Epochs before end to disable mosaic (default: 0).",
    )

    return parser


if __name__ == "__main__":
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.epochs <= 0:
        parser.error("--epochs must be greater than zero")

    if args.imgsz <= 0:
        parser.error("--imgsz must be greater than zero")

    if args.batch <= 0:
        parser.error("--batch must be greater than zero")

    if args.workers < 0:
        parser.error("--workers cannot be negative")

    try:
        validate_augmentation_params(args.mosaic, args.scale, args.close_mosaic)
    except ValueError as error:
        parser.error(str(error))

    train_localizer(
        args.data,
        args.epochs,
        args.imgsz,
        args.batch,
        args.workers,
        args.seed,
        args.approve_reviewed_dataset,
        mosaic=args.mosaic,
        scale=args.scale,
        close_mosaic=args.close_mosaic,
    )
