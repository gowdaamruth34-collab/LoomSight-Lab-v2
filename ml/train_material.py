
"""
LoomSight Lab — Independent Fabric Material Category Training

Trains on the genuine folder labels in datasets/material_raw/extracted.
Preserves the official train/valid/test split.
Exports an ONNX model and evaluates the untouched test split.
"""

import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader

from prepare_material_dataset import prepare_material_dataset
from train_classifier import (
    DEFAULT_NUM_WORKERS,
    FabricManifestDataset,
    build_model,
    export_to_onnx,
    train_single,
)


def load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def evaluate_test_set(
    arch: str,
    checkpoint_path: Path,
    manifest: dict,
    batch_size: int,
    num_workers: int,
    output_path: Path,
) -> dict:
    classes = manifest["classes"]
    test_items = manifest["splits"]["test_standard"]

    if not test_items:
        raise ValueError("The independent test split is empty.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    test_dataset = FabricManifestDataset(
        test_items,
        condition_aware=False,
        is_train=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = build_model(arch, len(classes))
    model.load_state_dict(load_checkpoint(checkpoint_path))
    model.to(device)
    model.eval()

    actual = []
    predicted = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            predictions = logits.argmax(dim=1).cpu().tolist()

            predicted.extend(predictions)
            actual.extend(labels.tolist())

    accuracy = accuracy_score(actual, predicted)
    report = classification_report(
        actual,
        predicted,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        actual,
        predicted,
        labels=list(range(len(classes))),
    ).tolist()

    results = {
        "architecture": arch,
        "test_images": len(actual),
        "test_accuracy": float(accuracy),
        "class_names": classes,
        "classification_report": report,
        "confusion_matrix": matrix,
        "evaluation_split": "original_test",
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("\n[INDEPENDENT MATERIAL TEST RESULTS]")
    print(f"Architecture: {arch}")
    print(f"Test images: {len(actual)}")
    print(f"Test accuracy: {accuracy:.4f}")
    print("\nPer-class metrics:")
    print(
        classification_report(
            actual,
            predicted,
            labels=list(range(len(classes))),
            target_names=classes,
            zero_division=0,
        )
    )
    print("Confusion matrix:")
    print(matrix)
    print(f"\nTest report saved: {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate the fabric material classifier."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/material_raw/extracted"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/material_manifest.json"),
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="MobileNetV3Small",
        choices=[
            "MobileNetV2",
            "MobileNetV3Small",
            "EfficientNet-B0",
        ],
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = prepare_material_dataset(
        args.dataset,
        args.manifest,
    )

    checkpoint_dir = Path("ml/checkpoints/material")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\nTraining {args.arch} on "
        f"{len(manifest['classes'])} original fabric categories..."
    )

    run = train_single(
        arch=args.arch,
        condition_aware=True,
        manifest=manifest,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        checkpoints_dir=checkpoint_dir,
        num_workers=args.num_workers,
    )

    print(
        f"\nBest validation accuracy: "
        f"{run['best_val_acc']:.4f}"
    )

    export_to_onnx(
        args.arch,
        Path(run["checkpoint"]),
        Path("models/material_classifier.onnx"),
        manifest["classes"],
    )

    evaluate_test_set(
        arch=args.arch,
        checkpoint_path=Path(run["checkpoint"]),
        manifest=manifest,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        output_path=Path(
            "ml/reports/material_test_report.json"
        ),
    )

    summary_path = checkpoint_dir / "training_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(run, file, indent=2)

    print("\n[MATERIAL TRAINING COMPLETE]")
    print("ONNX: models/material_classifier.onnx")
    print("Metadata: models/material_classifier.meta.json")
    print("Test report: ml/reports/material_test_report.json")


if __name__ == "__main__":
    main()
