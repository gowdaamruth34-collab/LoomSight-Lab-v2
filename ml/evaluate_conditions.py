"""
LoomSight Lab — Varying Image Conditions Research Evaluation
Evaluates MobileNetV2, MobileNetV3Small, and EfficientNet-B0 checkpoints on:
  - Standard Test Split
  - Varying Conditions Test Split (Augmented)
  - Optional Independent Real-World Test Directory
  - Optional Separate Cotton vs Polyester Material Subgroups
  - Optional snapshot of existing localizer validation metadata (not evaluated here)
Outputs verified experimental metrics to models/experiment_results.json.
"""

import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torchvision import transforms

from conditions import CONDITION_TRANSFORMS
from prepare_dataset import VALID_EXTENSIONS
from train_classifier import IMAGENET_MEAN, IMAGENET_STD, _safe_load_state, build_model, export_to_onnx, set_seed


def collect_folder_items(folder: Path, classes: List[str]) -> List[Dict]:
    class_to_idx = {c: idx for idx, c in enumerate(classes)}
    items: List[Dict] = []
    if not folder.exists():
        return items
    for cls_dir in sorted([d for d in folder.iterdir() if d.is_dir()]):
        if cls_dir.name not in class_to_idx:
            continue
        lbl = class_to_idx[cls_dir.name]
        for img_path in sorted(
            [p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
        ):
            items.append({"path": str(img_path.resolve()), "class_name": cls_dir.name, "label": lbl})
    return items


def eval_checkpoint_on_items(
    arch: str,
    condition_mode: str,
    ckpt_path: Path,
    items: List[Dict],
    classes: List[str],
    apply_varying: bool,
    test_split_label: str,
    seed: int,
) -> Dict:
    set_seed(seed)
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    model = build_model(arch, len(classes))
    model.load_state_dict(_safe_load_state(ckpt_path))
    model.eval()

    tmp_onnx = ckpt_path.with_suffix(".eval.onnx")
    export_to_onnx(arch, ckpt_path, tmp_onnx, classes)
    sess = ort.InferenceSession(str(tmp_onnx), providers=["CPUExecutionProvider"])
    model_size_mb = round(tmp_onnx.stat().st_size / (1024 * 1024), 3)
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)

    cond_items = list(CONDITION_TRANSFORMS.items())
    y_true: List[int] = []
    y_pred: List[int] = []
    latencies_ms: List[float] = []
    per_condition_correct: Dict[str, List[int]] = {k: [0, 0] for k in CONDITION_TRANSFORMS.keys()}

    for idx, rec in enumerate(items):
        img = Image.open(rec["path"]).convert("RGB")
        cond_name = None
        if apply_varying:
            cond_name, fn = cond_items[idx % len(cond_items)]
            img = fn(img)

        tensor = tf(img).unsqueeze(0).numpy()
        t0 = time.perf_counter()
        logits = sess.run(["logits"], {"input": tensor})[0]
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

        pred = int(np.argmax(logits[0]))
        true_lbl = int(rec["label"])
        y_true.append(true_lbl)
        y_pred.append(pred)

        if cond_name is not None:
            per_condition_correct[cond_name][1] += 1
            if pred == true_lbl:
                per_condition_correct[cond_name][0] += 1

    tmp_onnx.unlink(missing_ok=True)
    tmp_onnx.with_suffix(".meta.json").unlink(missing_ok=True)

    acc = float(accuracy_score(y_true, y_pred))
    prec, rec_s, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(classes))), average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist()

    return {
        "row": {
            "architecture": arch,
            "conditionMode": condition_mode,
            "testSplit": test_split_label,
            "accuracy": round(acc, 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec_s), 4),
            "f1Score": round(float(f1), 4),
            "modelSizeMb": model_size_mb,
            "parametersMillions": params_m,
            "inferenceTimeMs": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
            "perClass": [
                {
                    "className": classes[i],
                    "precision": round(float(p_cls[i]), 4),
                    "recall": round(float(r_cls[i]), 4),
                    "f1Score": round(float(f1_cls[i]), 4),
                    "support": int(sup_cls[i]),
                }
                for i in range(len(classes))
            ],
            "confusionMatrix": {"labels": classes, "matrix": cm},
        },
        "perCondition": per_condition_correct,
        "sampleCount": len(y_true),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained models under standard & varying conditions.")
    parser.add_argument("--manifest", type=Path, default=Path("datasets/manifest.json"))
    parser.add_argument("--checkpoints", type=Path, default=Path("ml/checkpoints"))
    parser.add_argument("--independent-test", type=Path, default=Path("datasets/independent_test"))
    parser.add_argument("--material-test", type=Path, default=Path("datasets/material_defect_test"))
    parser.add_argument(
        "--localizer-meta",
        type=Path,
        default=Path("models/defect_localizer_finetuned.meta.json"),
        help="Metadata snapshot only; this script does not evaluate the detector.",
    )
    parser.add_argument("--output", type=Path, default=Path("models/experiment_results.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with args.manifest.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    classes = manifest["classes"]
    independent_items = collect_folder_items(args.independent_test, classes)

    material_subgroups: Dict[str, List[Dict]] = {}
    if args.material_test.exists():
        for mat_dir in sorted([d for d in args.material_test.iterdir() if d.is_dir()]):
            mat_items = collect_folder_items(mat_dir, classes)
            if mat_items:
                material_subgroups[mat_dir.name] = mat_items

    rows = []
    material_evaluations = []
    std_cond_acc = None
    cond_aware_acc = None

    for arch in ["MobileNetV2", "MobileNetV3Small", "EfficientNet-B0"]:
        slug = arch.lower().replace("-", "_")
        for mode_slug, mode_label in [("std", "Standard Baseline"), ("cond", "Condition-Aware")]:
            ckpt = args.checkpoints / f"{slug}_{mode_slug}.pt"
            if not ckpt.exists():
                print(f"Skipping missing checkpoint: {ckpt}")
                continue

            res_std = eval_checkpoint_on_items(
                arch, mode_label, ckpt, manifest["splits"]["test_standard"], classes, False, "Standard Test", args.seed
            )
            res_var = eval_checkpoint_on_items(
                arch, mode_label, ckpt, manifest["splits"]["test_varying"], classes, True, "Varying Conditions Test", args.seed
            )
            rows.append(res_std["row"])
            rows.append(res_var["row"])

            if independent_items:
                res_ind = eval_checkpoint_on_items(
                    arch,
                    mode_label,
                    ckpt,
                    independent_items,
                    classes,
                    False,
                    "Independent Real-World Test",
                    args.seed,
                )
                rows.append(res_ind["row"])

            for mat_name, mat_items in material_subgroups.items():
                res_mat = eval_checkpoint_on_items(
                    arch,
                    mode_label,
                    ckpt,
                    mat_items,
                    classes,
                    False,
                    f"{mat_name.title()} Test Set",
                    args.seed,
                )
                material_evaluations.append({
                    "material": mat_name.replace("_", " ").title(),
                    "architecture": arch,
                    "conditionMode": mode_label,
                    "testSplit": "Independent Real-World",
                    "accuracy": res_mat["row"]["accuracy"],
                    "precision": res_mat["row"]["precision"],
                    "recall": res_mat["row"]["recall"],
                    "f1Score": res_mat["row"]["f1Score"],
                    "sampleCount": res_mat["sampleCount"],
                })

            if mode_slug == "std":
                std_cond_acc = res_var["perCondition"]
            else:
                cond_aware_acc = res_var["perCondition"]

    condition_breakdown = []
    if std_cond_acc and cond_aware_acc:
        for cond_name in CONDITION_TRANSFORMS.keys():
            s_ok, s_tot = std_cond_acc[cond_name]
            c_ok, c_tot = cond_aware_acc[cond_name]
            condition_breakdown.append({
                "condition": cond_name,
                "standardModelAcc": round(s_ok / max(1, s_tot), 4),
                "conditionAwareAcc": round(c_ok / max(1, c_tot), 4),
                "sampleCount": max(s_tot, c_tot),
            })

    localization_metrics: Optional[Dict] = None
    localization_metrics_source: Optional[str] = None
    if args.localizer_meta.exists():
        try:
            loc_meta = json.loads(args.localizer_meta.read_text(encoding="utf-8"))
            if not isinstance(loc_meta, dict):
                raise ValueError("Localizer metadata must be a JSON object.")
            val_metrics = loc_meta.get("validationMetrics") or {}
            if "mAP50" in val_metrics:
                localization_metrics = {
                    "architecture": loc_meta.get("architecture", "YOLOv8n"),
                    "mAP50": float(val_metrics.get("mAP50", 0.0)),
                    "mAP50_95": float(val_metrics.get("mAP50_95", 0.0)),
                    "meanIoU": val_metrics.get("meanIoU"),
                    "evaluatedImages": val_metrics.get("evaluatedImages"),
                }
                localization_metrics_source = str(args.localizer_meta.resolve())
        except (OSError, json.JSONDecodeError, ValueError) as error:
            print(
                f"Could not read localizer metadata {args.localizer_meta}: {error}",
                file=sys.stderr,
            )

    payload = {
        "datasetAudit": {
            "datasetPath": manifest["dataset_path"],
            "totalImages": manifest["total_valid_images"],
            "classes": [{"name": k, "count": v} for k, v in manifest["class_distribution"].items()],
            "duplicatesRemoved": manifest["duplicates_removed"],
            "corruptedRemoved": manifest["corrupted_removed"],
            "splitCounts": {
                "train": len(manifest["splits"]["train"]),
                "val": len(manifest["splits"]["val"]),
                "testStandard": len(manifest["splits"]["test_standard"]),
                "testVarying": len(manifest["splits"]["test_varying"]),
                "testIndependent": len(independent_items),
            },
        },
        "results": rows,
        "conditionBreakdown": condition_breakdown,
        "materialEvaluations": material_evaluations,
        "localizationMetrics": localization_metrics,
        "localizationMetricsSource": localization_metrics_source,
        "generatedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": args.seed,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved experimental evaluation metrics to {args.output}")


if __name__ == "__main__":
    main()
