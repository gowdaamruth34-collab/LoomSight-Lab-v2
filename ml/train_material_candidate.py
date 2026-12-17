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


TARGET_EVAL_MATERIALS = ("Cotton", "Polyester", "Denim", "Silk", "Viscose", "Wool")


def evaluate_logits_with_ood_gate(
    classes: list[str],
    logits_row: np.ndarray,
    *,
    confidence_threshold: float = 0.65,
    temperature: float = 1.5,
    min_probability_margin: float = 0.40,
    max_normalized_entropy: float = 0.68,
    min_logit_margin: float = 1.0,
    max_free_energy: float | None = None,
) -> dict:
    safe_temp = float(temperature) if temperature > 0 else 1.0
    scaled = logits_row / safe_temp
    shifted = scaled - np.max(scaled)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps)

    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])
    top_prob = float(probs[top_idx])
    second_prob = float(probs[order[1]]) if len(order) > 1 else 0.0
    top_category = classes[top_idx].strip()
    norm_category = top_category.lower()
    prob_margin = top_prob - second_prob

    eps_probs = np.clip(probs, 1e-12, 1.0)
    entropy = float(-np.sum(eps_probs * np.log(eps_probs)))
    norm_entropy = entropy / float(np.log(len(probs))) if len(probs) > 1 else 0.0

    sorted_logits = np.sort(logits_row)[::-1]
    logit_margin = float(sorted_logits[0] - (sorted_logits[1] if len(sorted_logits) > 1 else sorted_logits[0]))
    max_logit = float(sorted_logits[0])
    free_energy = float(-(max_logit + np.log(np.sum(np.exp(logits_row - max_logit)))))

    rejection_reason = None
    if norm_category not in {"cotton", "polyester"}:
        rejection_reason = "unsupported_category"
    elif top_prob < confidence_threshold:
        rejection_reason = "below_confidence_threshold"
    elif prob_margin < min_probability_margin:
        rejection_reason = "insufficient_probability_margin"
    elif norm_entropy > max_normalized_entropy:
        rejection_reason = "high_prediction_entropy"
    elif logit_margin < min_logit_margin:
        rejection_reason = "insufficient_logit_margin"
    elif max_free_energy is not None and free_energy > max_free_energy:
        rejection_reason = "high_ood_energy"

    prediction = (
        ("Cotton" if norm_category == "cotton" else "Polyester")
        if rejection_reason is None
        else "Unknown"
    )
    return {
        "prediction": prediction,
        "confidence": top_prob,
        "topCategory": top_category,
        "rejectionReason": rejection_reason,
        "freeEnergy": free_energy,
        "logitMargin": logit_margin,
        "normalizedEntropy": norm_entropy,
    }


def calibrate_validation_ood_gate(
    model: nn.Module,
    val_loader: DataLoader,
    classes: list[str],
) -> dict:
    logits_batches, targets_batches = [], []
    model.eval()
    with torch.no_grad():
        for x, y in val_loader:
            logits_batches.append(model(x).cpu().numpy())
            targets_batches.append(y.cpu().numpy())

    if not logits_batches:
        return {
            "temperature": 1.5,
            "confidenceThreshold": 0.65,
            "minProbabilityMargin": 0.40,
            "maxNormalizedEntropy": 0.68,
            "minLogitMargin": 1.0,
            "maxFreeEnergy": None,
            "oodCalibrated": False,
        }

    val_logits = np.concatenate(logits_batches, axis=0)
    val_targets = np.concatenate(targets_batches, axis=0)

    # Validation-only grid search for temperature minimizing NLL in [1.0, 3.0]
    best_temp = 1.5
    best_nll = float("inf")
    logits_t = torch.from_numpy(val_logits).float()
    targets_t = torch.from_numpy(val_targets).long()
    ce = nn.CrossEntropyLoss()
    for cand_temp in np.linspace(1.0, 3.0, 21):
        loss = float(ce(logits_t / float(cand_temp), targets_t).item())
        if loss < best_nll:
            best_nll = loss
            best_temp = round(float(cand_temp), 2)

    supported_indices = {
        idx for idx, name in enumerate(classes)
        if name.strip().lower() in {"cotton", "polyester"}
    }
    supported_energies = []
    for row, target_idx in zip(val_logits, val_targets):
        if int(target_idx) in supported_indices and int(np.argmax(row)) == int(target_idx):
            max_l = float(np.max(row))
            energy = float(-(max_l + np.log(np.sum(np.exp(row - max_l)))))
            supported_energies.append(energy)

    max_free_energy = (
        round(float(np.percentile(supported_energies, 95)), 4)
        if len(supported_energies) >= 10
        else None
    )

    return {
        "temperature": best_temp,
        "confidenceThreshold": 0.65,
        "minProbabilityMargin": 0.40,
        "maxNormalizedEntropy": 0.68,
        "minLogitMargin": 1.0,
        "maxFreeEnergy": max_free_energy,
        "oodCalibrated": False,
    }


def evaluate_separate_materials(
    model: nn.Module,
    raw_manifest: dict,
    model_classes: list[str],
    gate_params: dict,
    batch_size: int,
) -> dict:
    test_records = raw_manifest.get("splits", {}).get("test_standard", [])
    by_class: dict[str, list[dict]] = {}
    for item in test_records:
        by_class.setdefault(item["class_name"], []).append(item)

    eval_names = list(TARGET_EVAL_MATERIALS)
    for cls in model_classes:
        if cls not in eval_names:
            eval_names.append(cls)

    results = {}
    model.eval()
    for material_name in eval_names:
        items = by_class.get(material_name, [])
        is_supported = material_name in {"Cotton", "Polyester"}
        if not items:
            results[material_name] = {
                "expectedBehavior": f"Accept {material_name}" if is_supported else "Reject as Unknown / Needs Review",
                "status": "not_evaluated_missing_split_samples",
                "imagesTested": 0,
            }
            continue

        ds = TextureMaterialDataset(items, is_train=False)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        accepted_cotton = 0
        accepted_polyester = 0
        rejected_unknown = 0
        reasons: dict[str, int] = {}

        with torch.no_grad():
            for x, _ in loader:
                logits_np = model(x).cpu().numpy()
                for row in logits_np:
                    res = evaluate_logits_with_ood_gate(
                        model_classes,
                        row,
                        confidence_threshold=gate_params["confidenceThreshold"],
                        temperature=gate_params["temperature"],
                        min_probability_margin=gate_params["minProbabilityMargin"],
                        max_normalized_entropy=gate_params["maxNormalizedEntropy"],
                        min_logit_margin=gate_params["minLogitMargin"],
                        max_free_energy=gate_params.get("maxFreeEnergy"),
                    )
                    if res["prediction"] == "Cotton":
                        accepted_cotton += 1
                    elif res["prediction"] == "Polyester":
                        accepted_polyester += 1
                    else:
                        rejected_unknown += 1
                        r = res["rejectionReason"] or "unknown"
                        reasons[r] = reasons.get(r, 0) + 1

        tested = len(items)
        correct_decision = (
            accepted_cotton if material_name == "Cotton"
            else accepted_polyester if material_name == "Polyester"
            else rejected_unknown
        )
        entry = {
            "expectedBehavior": f"Accept {material_name}" if is_supported else "Reject as Unknown / Needs Review",
            "status": "evaluated",
            "imagesTested": tested,
            "acceptedCotton": accepted_cotton,
            "acceptedPolyester": accepted_polyester,
            "rejectedUnknown": rejected_unknown,
            "decisionRate": round(correct_decision / tested, 4),
            "rejectionReasons": reasons,
        }
        if not is_supported:
            entry["oodFalseAcceptanceRate"] = round(
                (accepted_cotton + accepted_polyester) / tested, 4
            )
        results[material_name] = entry

    return results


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

    # Calibrate temperature and conservative energy threshold strictly on validation split
    gate_params = calibrate_validation_ood_gate(model, val_loader, classes)
    per_material_eval = evaluate_separate_materials(
        model,
        raw,
        classes,
        gate_params,
        args.batch_size,
    )
    ood_evaluated = all(
        per_material_eval.get(m, {}).get("status") == "evaluated"
        for m in ("Denim", "Silk", "Viscose", "Wool")
    )
    gate_params["oodCalibrated"] = ood_evaluated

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
        "confidenceThreshold": gate_params["confidenceThreshold"],
        "temperature": gate_params["temperature"],
        "minProbabilityMargin": gate_params["minProbabilityMargin"],
        "maxNormalizedEntropy": gate_params["maxNormalizedEntropy"],
        "minLogitMargin": gate_params["minLogitMargin"],
        "maxFreeEnergy": gate_params["maxFreeEnergy"],
        "oodCalibrated": gate_params["oodCalibrated"],
        "normalClassNames": ["normal", "normal_fabric", "good", "clean", "defect_free"],
    }, indent=2), encoding="utf-8")

    out_report = {
        "architecture": args.arch,
        "subset": args.subset,
        "classes": classes,
        "best_val_acc": round(float(best_val_acc), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_images": len(tt),
        "ood_gate_calibration": gate_params,
        "ood_validation_status": (
            "evaluated_on_manifest_ood_test_folders"
            if ood_evaluated
            else "not_independently_validated_missing_ood_samples"
        ),
        "per_material_evaluation": per_material_eval,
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
    print("Per-material OOD/supported evaluation:", json.dumps(per_material_eval, indent=2))
    print("Confusion matrix:", cm)
    print("Saved report:", rep_path)


if __name__ == "__main__":
    main()

