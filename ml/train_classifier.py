
"""
LoomSight Lab — Defect Classification Training, Evaluation & ONNX Export

Trains MobileNetV2, MobileNetV3Small, or EfficientNet-B0
using standard image preprocessing.

Workflow:
1. Train on the training split.
2. Select the best checkpoint using validation accuracy.
3. Evaluate the selected checkpoint on untouched test_standard.
4. Save independent test metrics and confusion matrix.
5. Export the selected model to ONNX.
"""

import argparse
import inspect
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from conditions import CONDITION_TRANSFORMS


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEFAULT_NUM_WORKERS = 0 if os.name == "nt" else 2


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DATASET
# ============================================================

class FabricManifestDataset(Dataset):

    def __init__(
        self,
        items: List[Dict],
        img_size: int = 224,
        condition_aware: bool = False,
        is_train: bool = True,
        seed: int = 42,
    ):
        self.items = items
        self.img_size = img_size
        self.condition_aware = condition_aware
        self.is_train = is_train
        self.rng = random.Random(seed)

        self.cond_funcs = list(CONDITION_TRANSFORMS.values())

        if is_train:
            self.base_tf = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(
                    IMAGENET_MEAN,
                    IMAGENET_STD,
                ),
            ])
        else:
            self.base_tf = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    IMAGENET_MEAN,
                    IMAGENET_STD,
                ),
            ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:

        rec = self.items[idx]

        with Image.open(rec["path"]) as source:
            img = source.convert("RGB")

        if (
            self.is_train
            and self.condition_aware
            and self.rng.random() < 0.65
            and self.cond_funcs
        ):
            fn = self.rng.choice(self.cond_funcs)
            img = fn(img)

        return self.base_tf(img), int(rec["label"])


# ============================================================
# MODEL ARCHITECTURES
# ============================================================

def build_model(arch: str, num_classes: int) -> nn.Module:

    if arch == "MobileNetV2":

        model = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.DEFAULT
        )

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            num_classes,
        )

        return model

    if arch == "MobileNetV3Small":

        model = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.DEFAULT
        )

        model.classifier[3] = nn.Linear(
            model.classifier[3].in_features,
            num_classes,
        )

        return model

    if arch == "EfficientNet-B0":

        model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT
        )

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            num_classes,
        )

        return model

    raise ValueError(f"Unsupported architecture: {arch}")


# ============================================================
# CLASS IMBALANCE HANDLING
# ============================================================

def compute_class_weights(
    train_items: List[Dict],
    num_classes: int,
) -> torch.Tensor:

    counts = Counter(
        int(record["label"])
        for record in train_items
    )

    total = max(1, len(train_items))

    weights = []

    for class_id in range(num_classes):

        count = max(
            1,
            counts.get(class_id, 1),
        )

        weight = total / (num_classes * count)

        weights.append(
            min(5.0, max(0.25, weight))
        )

    return torch.tensor(
        weights,
        dtype=torch.float32,
    )


# ============================================================
# TRAINING
# ============================================================

def train_single(
    arch: str,
    condition_aware: bool,
    manifest: Dict,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    checkpoints_dir: Path,
    num_workers: int = DEFAULT_NUM_WORKERS,
    balanced_loss: bool = True,
) -> Dict:

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    classes = manifest["classes"]
    num_classes = len(classes)

    train_items = manifest["splits"]["train"]
    val_items = manifest["splits"]["val"]

    train_ds = FabricManifestDataset(
        train_items,
        condition_aware=condition_aware,
        is_train=True,
        seed=seed,
    )

    val_ds = FabricManifestDataset(
        val_items,
        condition_aware=False,
        is_train=False,
        seed=seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = build_model(
        arch,
        num_classes,
    ).to(device)

    if balanced_loss:

        cls_weights = compute_class_weights(
            train_items,
            num_classes,
        ).to(device)

        criterion = nn.CrossEntropyLoss(
            weight=cls_weights
        )

    else:

        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs),
    )

    best_val_acc = -1.0

    mode_slug = (
        "cond" if condition_aware else "std"
    )

    ckpt_path = checkpoints_dir / (
        f"{arch.lower().replace('-', '_')}_{mode_slug}.pt"
    )

    print(
        f"\nDevice: {device}"
        f" | Architecture: {arch}"
        f" | Training images: {len(train_items)}"
        f" | Validation images: {len(val_items)}"
    )

    for epoch in range(1, epochs + 1):

        model.train()

        running_loss = 0.0

        for x, y in train_loader:

            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(x)

            loss = criterion(
                logits,
                y,
            )

            loss.backward()
            optimizer.step()

            running_loss += (
                float(loss.item()) * y.size(0)
            )

        scheduler.step()

        # Validation
        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for x, y in val_loader:

                x = x.to(device)
                y = y.to(device)

                predictions = model(x).argmax(dim=1)

                correct += int(
                    (predictions == y).sum().item()
                )

                total += y.size(0)

        val_acc = correct / max(1, total)

        # Save best validation checkpoint
        if val_acc > best_val_acc:

            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                ckpt_path,
            )

        avg_loss = (
            running_loss / max(1, len(train_items))
        )

        print(
            f"[{arch} | {mode_slug}] "
            f"Epoch {epoch:02d}/{epochs} "
            f"- Loss: {avg_loss:.4f} "
            f"- Val Acc: {val_acc:.4f}"
        )

    return {
        "architecture": arch,
        "condition_aware": condition_aware,
        "best_val_acc": round(best_val_acc, 4),
        "checkpoint": str(ckpt_path),
        "params_millions": round(
            sum(p.numel() for p in model.parameters()) / 1e6,
            3,
        ),
    }


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def _safe_load_state(ckpt_path: Path):

    try:

        return torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=True,
        )

    except TypeError:

        return torch.load(
            ckpt_path,
            map_location="cpu",
        )


# ============================================================
# INDEPENDENT TEST EVALUATION
# ============================================================

def evaluate_checkpoint(
    arch: str,
    ckpt_path: Path,
    test_items: List[Dict],
    classes: List[str],
    batch_size: int = 16,
    num_workers: int = DEFAULT_NUM_WORKERS,
) -> Dict:
    """
    Evaluate a selected checkpoint on an untouched test split.

    This function does not train, tune, or modify the model.
    """

    if not test_items:
        raise ValueError(
            "The independent test split is empty."
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    test_ds = FabricManifestDataset(
        test_items,
        condition_aware=False,
        is_train=False,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = build_model(
        arch,
        len(classes),
    )

    model.load_state_dict(
        _safe_load_state(ckpt_path)
    )

    model = model.to(device)
    model.eval()

    y_true = []
    y_pred = []

    print(
        f"\nEvaluating independent test set: "
        f"{len(test_items)} images"
    )

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            logits = model(images)

            predictions = logits.argmax(
                dim=1
            ).cpu().tolist()

            y_pred.extend(predictions)
            y_true.extend(labels.tolist())

    label_ids = list(range(len(classes)))

    metrics = {

        "architecture": arch,

        "checkpoint": str(ckpt_path),

        "test_samples": len(y_true),

        "classes": classes,

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=label_ids,
                average="macro",
                zero_division=0,
            )
        ),

        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=label_ids,
                average="macro",
                zero_division=0,
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=label_ids,
                average="macro",
                zero_division=0,
            )
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=label_ids,
        ).tolist(),

        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=label_ids,
            target_names=classes,
            output_dict=True,
            zero_division=0,
        ),

    }

    print("\n" + "=" * 55)
    print("INDEPENDENT TEST RESULTS")
    print("=" * 55)

    print(
        f"Architecture : {arch}"
    )

    print(
        f"Test samples : {metrics['test_samples']}"
    )

    print(
        f"Accuracy     : {metrics['accuracy']:.4f}"
    )

    print(
        f"Macro F1     : {metrics['macro_f1']:.4f}"
    )

    print(
        f"Macro Recall : {metrics['macro_recall']:.4f}"
    )

    print(
        "\nConfusion matrix "
        "(rows = actual, columns = predicted):"
    )

    print(
        np.array(
            metrics["confusion_matrix"]
        )
    )

    print("\nPer-class results:")

    for class_name in classes:

        result = metrics[
            "classification_report"
        ][class_name]

        print(
            f"{class_name:15s} "
            f"Precision={result['precision']:.4f} "
            f"Recall={result['recall']:.4f} "
            f"F1={result['f1-score']:.4f} "
            f"Support={int(result['support'])}"
        )

    print("=" * 55)

    return metrics


# ============================================================
# ONNX EXPORT
# ============================================================

def export_to_onnx(
    arch: str,
    ckpt_path: Path,
    onnx_path: Path,
    classes: List[str],
    img_size: int = 224,
    normal_class_names: Optional[List[str]] = None,
) -> None:

    model = build_model(
        arch,
        len(classes),
    )

    model.load_state_dict(
        _safe_load_state(ckpt_path)
    )

    model.eval()

    dummy = torch.randn(
        1,
        3,
        img_size,
        img_size,
        dtype=torch.float32,
    )

    onnx_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    export_kwargs = {

        "input_names": ["input"],

        "output_names": ["logits"],

        "opset_version": 17,

        "dynamic_axes": {
            "input": {0: "batch"},
            "logits": {0: "batch"},
        },

    }

    if "dynamo" in inspect.signature(
        torch.onnx.export
    ).parameters:

        export_kwargs["dynamo"] = False

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        **export_kwargs,
    )

    onnx_model = onnx.load(
        str(onnx_path)
    )

    onnx.checker.check_model(
        onnx_model
    )

    # PyTorch vs ONNX parity
    with torch.no_grad():

        pt_out = model(dummy).numpy()

    sess = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )

    ort_out = sess.run(
        ["logits"],
        {"input": dummy.numpy()},
    )[0]

    max_diff = float(
        np.max(
            np.abs(pt_out - ort_out)
        )
    )

    print(
        f"\n[ONNX Parity Check] "
        f"max_abs_diff = {max_diff:.6e}"
    )

    assert max_diff < 1e-3, (
        f"ONNX parity check failed: diff={max_diff}"
    )

    param_count = int(
        sum(
            p.numel()
            for p in model.parameters()
        )
    )

    meta_path = onnx_path.with_suffix(
        ".meta.json"
    )

    with meta_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            {
                "architecture": arch,
                "classes": classes,
                "inputSize": [img_size, img_size],
                "parameterCount": param_count,
                "confidenceThreshold": 0.65,
                "normalClassNames": (
                    normal_class_names
                    or [
                        "normal",
                        "normal_fabric",
                        "good",
                        "clean",
                        "defect_free",
                    ]
                ),
            },
            f,
            indent=2,
        )

    print(
        f"ONNX model exported: {onnx_path}"
    )

    print(
        f"ONNX metadata saved: {meta_path}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Train, independently evaluate, "
            "and export textile defect classifiers."
        )
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/manifest.json"),
    )

    parser.add_argument(
        "--architectures",
        nargs="+",
        default=[
            "MobileNetV2",
            "MobileNetV3Small",
        ],
        choices=[
            "MobileNetV2",
            "MobileNetV3Small",
            "EfficientNet-B0",
        ],
    )

    parser.add_argument(
        "--modes",
        nargs="+",
        default=["std"],
        choices=["std", "cond"],
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
    )

    parser.add_argument(
        "--no-balanced-loss",
        action="store_true",
    )

    args = parser.parse_args()

    # Load manifest
    with args.manifest.open(
        "r",
        encoding="utf-8",
    ) as f:

        manifest = json.load(f)

    classes = manifest["classes"]

    required_splits = [
        "train",
        "val",
        "test_standard",
    ]

    for split_name in required_splits:

        if split_name not in manifest["splits"]:

            raise KeyError(
                f"Required dataset split missing: {split_name}"
            )

        if not manifest["splits"][split_name]:

            raise ValueError(
                f"Dataset split is empty: {split_name}"
            )

    # Validate labels
    for split_name in required_splits:

        for record in manifest["splits"][split_name]:

            label = int(record["label"])

            if label < 0 or label >= len(classes):

                raise ValueError(
                    f"Invalid label {label} in {split_name}: "
                    f"{record.get('path')}"
                )

    print("\nDataset verification")

    print("Classes:", classes)

    for split_name in required_splits:

        items = manifest["splits"][split_name]

        counts = Counter(
            int(record["label"])
            for record in items
        )

        print(
            f"{split_name}: {len(items)} images"
        )

        for class_id, class_name in enumerate(classes):

            print(
                f"  {class_name}: "
                f"{counts.get(class_id, 0)}"
            )

    # Directories
    ckpt_dir = Path("ml/checkpoints")

    ckpt_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Training runs
    runs = []

    for arch in args.architectures:

        for mode_slug in args.modes:

            condition_aware = (
                mode_slug == "cond"
            )

            print(
                f"\nTraining {arch} "
                f"(condition_aware={condition_aware})..."
            )

            run_result = train_single(
                arch=arch,
                condition_aware=condition_aware,
                manifest=manifest,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                checkpoints_dir=ckpt_dir,
                num_workers=args.num_workers,
                balanced_loss=(
                    not args.no_balanced_loss
                ),
            )

            runs.append(
                run_result
            )

    if not runs:

        raise RuntimeError(
            "No training runs were completed."
        )

    # Select using validation accuracy ONLY
    best_run = max(
        runs,
        key=lambda run: run["best_val_acc"],
    )

    print(
        f"\nBest Selected Model: "
        f"{best_run['architecture']} "
        f"(Validation Accuracy: "
        f"{best_run['best_val_acc']:.4f})"
    )

    # Independent test evaluation
    test_items = manifest["splits"]["test_standard"]

    test_metrics = evaluate_checkpoint(
        arch=best_run["architecture"],
        ckpt_path=Path(best_run["checkpoint"]),
        test_items=test_items,
        classes=classes,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    metrics_path = (
        ckpt_dir / "test_standard_metrics.json"
    )

    with metrics_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            test_metrics,
            f,
            indent=2,
        )

    print(
        f"\nIndependent test metrics saved: "
        f"{metrics_path}"
    )

    # Export selected checkpoint
    # Preserve the filename expected by the existing server.
    export_to_onnx(
        best_run["architecture"],
        Path(best_run["checkpoint"]),
        Path("models/defect_classifier_cond.onnx"),
        classes,
    )

    # Save training summary
    summary_path = (
        ckpt_dir / "training_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            runs,
            f,
            indent=2,
        )

    print(
        f"\nTraining summary saved: {summary_path}"
    )

    print("\nTraining and evaluation pipeline completed.")
