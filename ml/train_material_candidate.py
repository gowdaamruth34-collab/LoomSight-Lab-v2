"""
LoomSight Lab — Texture-Preserving Material Classifier Candidate Trainer

Trains on untouched official splits from datasets/material_manifest.json
using texture-preserving augmentations (flips + mild brightness/contrast only,
no destructive blur/downscale) so weave sheen & thread structure remain intact.
Writes candidate artifacts ONLY to ml/checkpoints/material_candidate/ and
ml/reports/material_candidate_report.json. Does NOT overwrite active models.
"""

import argparse
import inspect
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TextureMaterialDataset(Dataset):
    def __init__(self, items, is_train: bool):
        self.items = items
        if is_train:
            self.tf = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.08),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        rec = self.items[idx]
        with Image.open(rec["path"]) as img:
            rgb = img.convert("RGB")
        return self.tf(rgb), int(rec["label"])


def build_model(arch: str, num_classes: int) -> nn.Module:
    if arch == "MobileNetV2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    if arch == "MobileNetV3Small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
        return m
    if arch == "EfficientNet-B0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    raise ValueError(f"Unsupported arch: {arch}")


def filter_manifest(manifest: dict, target_classes: list[str] | None):
    if not target_classes:
        return manifest["classes"], manifest["splits"]
    cls_to_idx = {c: i for i, c in enumerate(target_classes)}
    splits = {}
    for s in ["train", "val", "test_standard"]:
        out = []
        for item in manifest["splits"][s]:
            if item["class_name"] in cls_to_idx:
                copy = dict(item)
                copy["label"] = cls_to_idx[item["class_name"]]
                out.append(copy)
        splits[s] = out
    return target_classes, splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("datasets/material_manifest.json"))
    parser.add_argument("--arch", type=str, default="MobileNetV2", choices=["MobileNetV2", "MobileNetV3Small", "EfficientNet-B0"])
    parser.add_argument("--subset", type=str, default="3class", choices=["3class", "7class"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    raw = json.loads(args.manifest.read_text(encoding="utf-8"))
    target = ["Cotton", "Cotton MIxed", "Polyester"] if args.subset == "3class" else None
    classes, splits = filter_manifest(raw, target)
    num_classes = len(classes)

    train_ds = TextureMaterialDataset(splits["train"], is_train=True)
    val_ds = TextureMaterialDataset(splits["val"], is_train=False)
    test_ds = TextureMaterialDataset(splits["test_standard"], is_train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    counts = Counter(x["label"] for x in splits["train"])
    total = len(splits["train"])
    weights = torch.tensor([min(3.0, max(0.5, total / (num_classes * max(1, counts[i])))) for i in range(num_classes)], dtype=torch.float32)

    model = build_model(args.arch, num_classes)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    ckpt_dir = Path("ml/checkpoints/material_candidate")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{args.arch.lower().replace('-', '_')}_{args.subset}.pt"

    best_val_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * y.size(0)
        scheduler.step()

        model.eval()
        vp, vt = [], []
        with torch.no_grad():
            for x, y in val_loader:
                vp.extend(model(x).argmax(dim=1).tolist())
                vt.extend(y.tolist())
        val_acc = accuracy_score(vt, vp)
        print(f"Epoch {epoch:2d}/{args.epochs} | loss={tr_loss/len(train_ds):.4f} | val_acc={val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.eval()
    tp, tt = [], []
    with torch.no_grad():
        for x, y in test_loader:
            tp.extend(model(x).argmax(dim=1).tolist())
            tt.extend(y.tolist())

    test_acc = accuracy_score(tt, tp)
    report = classification_report(tt, tp, labels=list(range(num_classes)), target_names=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(tt, tp, labels=list(range(num_classes))).tolist()

    # Export candidate ONNX (separate from active models/)
    onnx_path = ckpt_dir / f"material_candidate_{args.arch.lower().replace('-', '_')}_{args.subset}.onnx"
    dummy = torch.randn(1, 3, 224, 224)
    export_kwargs = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "opset_version": 17,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)

    param_count = sum(p.numel() for p in model.parameters())
    meta_path = onnx_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps({
        "architecture": args.arch,
        "classes": classes,
        "inputSize": [224, 224],
        "parameterCount": param_count,
        "confidenceThreshold": 0.65,
        "normalClassNames": ["normal", "normal_fabric", "good", "clean", "defect_free"],
    }, indent=2), encoding="utf-8")

    out_report = {
        "architecture": args.arch,
        "subset": args.subset,
        "classes": classes,
        "best_val_acc": round(float(best_val_acc), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_images": len(tt),
        "classification_report": report,
        "confusion_matrix": cm,
        "candidate_onnx": str(onnx_path),
        "candidate_meta": str(meta_path),
    }
    rep_path = Path(f"ml/reports/material_candidate_{args.subset}_report.json")
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    print(f"\nTEST ACCURACY: {test_acc:.4f}")
    print(classification_report(tt, tp, labels=list(range(num_classes)), target_names=classes, zero_division=0))
    print("Confusion matrix:", cm)
    print("Saved report:", rep_path)


if __name__ == "__main__":
    main()
