
"""
LoomSight Lab - Three-Class Material Classifier
Classes: Cotton, Mixed, Polyester
Keeps original dataset and existing models untouched.
"""

import json
import sys
from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from train_classifier import (
    FabricManifestDataset,
    build_model,
    train_single,
    export_to_onnx,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "datasets" / "material_manifest.json"

CHECKPOINT_DIR = ROOT / "ml" / "checkpoints" / "material_3class"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "ml" / "reports"

ARCH = "MobileNetV3Small"
CLASSES = ["Cotton", "Mixed", "Polyester"]

# Original dataset label -> new three-class label
LABEL_MAP = {
    "Cotton": 0,
    "Cotton MIxed": 1,
    "Polyester": 2,
}

EPOCHS = 15
BATCH_SIZE = 16
LEARNING_RATE = 0.0003
SEED = 42


def prepare_manifest():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        original = json.load(f)

    result = {
        "classes": CLASSES,
        "class_to_idx": {
            name: index for index, name in enumerate(CLASSES)
        },
        "splits": {},
    }

    for split_name in ["train", "val", "test_standard"]:
        selected = []

        for item in original["splits"].get(split_name, []):
            class_name = item["class_name"]

            if class_name not in LABEL_MAP:
                continue

            new_item = dict(item)
            new_item["label"] = LABEL_MAP[class_name]
            new_item["class_name"] = CLASSES[new_item["label"]]

            selected.append(new_item)

        result["splits"][split_name] = selected

        print(
            f"{split_name}: {len(selected)} images | "
            f"{dict(Counter(x['class_name'] for x in selected))}"
        )

    if not result["splits"]["train"]:
        raise RuntimeError("No training images found.")

    if not result["splits"]["val"]:
        raise RuntimeError("No validation images found.")

    if not result["splits"]["test_standard"]:
        raise RuntimeError("No independent test images found.")

    return result


def evaluate_model(manifest, checkpoint):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = build_model(ARCH, len(CLASSES)).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    test_items = manifest["splits"]["test_standard"]

    test_dataset = FabricManifestDataset(
        test_items,
        img_size=224,
        condition_aware=False,
        is_train=False,
        seed=SEED,
    )

    loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    actual = []
    predicted = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            predictions = outputs.argmax(dim=1).cpu().tolist()

            actual.extend(labels.tolist())
            predicted.extend(predictions)

    accuracy = accuracy_score(actual, predicted)

    report = classification_report(
        actual,
        predicted,
        labels=[0, 1, 2],
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1, 2],
    ).tolist()

    print("\nINDEPENDENT TEST RESULTS")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification report:")
    print(
        classification_report(
            actual,
            predicted,
            labels=[0, 1, 2],
            target_names=CLASSES,
            zero_division=0,
        )
    )
    print("Confusion matrix:")
    print(matrix)

    return {
        "architecture": ARCH,
        "classes": CLASSES,
        "test_images": len(actual),
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": matrix,
    }


def main():
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nPreparing three-class material dataset...")
    manifest = prepare_manifest()

    print("\nTraining three-class material model...")
    summary = train_single(
        arch=ARCH,
        condition_aware=True,
        manifest=manifest,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        seed=SEED,
        checkpoints_dir=CHECKPOINT_DIR,
        num_workers=0,
        balanced_loss=True,
    )

    checkpoint = Path(summary["checkpoint"])

    print("\nEvaluating untouched independent test split...")
    report = evaluate_model(manifest, checkpoint)

    onnx_path = MODEL_DIR / "material_classifier_3class.onnx"

    print("\nExporting three-class ONNX model...")
    export_to_onnx(
        arch=ARCH,
        ckpt_path=checkpoint,
        onnx_path=onnx_path,
        classes=CLASSES,
        img_size=224,
    )

    report["training"] = summary
    report["onnx_model"] = str(onnx_path)

    report_path = REPORT_DIR / "material_3class_test_report.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nTHREE-CLASS TRAINING COMPLETE")
    print(f"Model: {onnx_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
