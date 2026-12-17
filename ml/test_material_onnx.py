
import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "models" / "material_classifier.onnx"
DEFAULT_META_PATH = ROOT / "models" / "material_classifier.meta.json"
DEFAULT_TEST_DIR = ROOT / "datasets" / "material_raw" / "extracted" / "test"

IMAGE_SIZE = (224, 224)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SUPPORTED_MATERIALS = ("Cotton", "Polyester")
TARGET_EVAL_MATERIALS = ("Cotton", "Polyester", "Denim", "Silk", "Viscose", "Wool")

DEFAULT_TEMPERATURE = 1.5
DEFAULT_CONFIDENCE_THRESHOLD = 0.65
DEFAULT_MIN_PROBABILITY_MARGIN = 0.40
DEFAULT_MAX_NORMALIZED_ENTROPY = 0.68
DEFAULT_MIN_LOGIT_MARGIN = 1.0


def looks_like_probability_distribution(values: Sequence[float]) -> bool:
    if not values:
        return False
    all_prob = all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in values)
    return all_prob and abs(sum(values) - 1.0) < 0.02


def softmax_with_temperature(values: Sequence[float], temperature: float = 1.0) -> List[float]:
    if not values:
        return []
    if looks_like_probability_distribution(values):
        return [float(v) for v in values]
    safe_temp = float(temperature) if math.isfinite(temperature) and temperature > 0 else 1.0
    scaled = [float(v) / safe_temp for v in values]
    max_val = max(scaled)
    exps = [math.exp(v - max_val) for v in scaled]
    denom = sum(exps) or 1.0
    return [e / denom for e in exps]


def compute_normalized_entropy(probabilities: Sequence[float]) -> float:
    if len(probabilities) <= 1:
        return 0.0
    entropy = 0.0
    for p in probabilities:
        if p > 1e-12:
            entropy -= p * math.log(p)
    max_entropy = math.log(len(probabilities))
    return min(1.0, max(0.0, entropy / max_entropy)) if max_entropy > 0 else 0.0


def evaluate_material_prediction(
    classes: Sequence[str],
    scores_or_probabilities: Iterable[float],
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    *,
    temperature: Optional[float] = None,
    min_probability_margin: float = DEFAULT_MIN_PROBABILITY_MARGIN,
    max_normalized_entropy: float = DEFAULT_MAX_NORMALIZED_ENTROPY,
    min_logit_margin: float = DEFAULT_MIN_LOGIT_MARGIN,
    max_free_energy: Optional[float] = None,
) -> Dict[str, Any]:
    raw_input = [float(v) for v in scores_or_probabilities]
    if not classes or len(classes) != len(raw_input):
        raise ValueError("Invalid classes or model output vector length.")

    input_are_probs = looks_like_probability_distribution(raw_input)
    applied_temp = (
        float(temperature)
        if temperature is not None
        else (1.0 if input_are_probs else DEFAULT_TEMPERATURE)
    )
    probabilities = (
        raw_input if input_are_probs else softmax_with_temperature(raw_input, applied_temp)
    )

    ranked = sorted(
        [(prob, idx) for idx, prob in enumerate(probabilities)],
        key=lambda item: item[0],
        reverse=True,
    )
    top_prob, top_idx = ranked[0]
    second_prob = ranked[1][0] if len(ranked) > 1 else 0.0
    top_category = str(classes[top_idx]).strip()
    normalized_category = top_category.lower()
    prob_margin = round(top_prob - second_prob, 6)
    norm_entropy = round(compute_normalized_entropy(probabilities), 6)

    logit_margin: Optional[float] = None
    free_energy: Optional[float] = None
    if not input_are_probs and raw_input:
        sorted_logits = sorted(raw_input, reverse=True)
        second_logit = sorted_logits[1] if len(sorted_logits) > 1 else sorted_logits[0]
        logit_margin = round(sorted_logits[0] - second_logit, 6)
        max_logit = sorted_logits[0]
        log_sum_exp = max_logit + math.log(
            sum(math.exp(v - max_logit) for v in raw_input)
        )
        free_energy = round(-log_sum_exp, 6)

    rejection_reason: Optional[str] = None
    if normalized_category not in {"cotton", "polyester"}:
        rejection_reason = "unsupported_category"
    elif top_prob < confidence_threshold:
        rejection_reason = "below_confidence_threshold"
    elif prob_margin < min_probability_margin:
        rejection_reason = "insufficient_probability_margin"
    elif norm_entropy > max_normalized_entropy:
        rejection_reason = "high_prediction_entropy"
    elif logit_margin is not None and logit_margin < min_logit_margin:
        rejection_reason = "insufficient_logit_margin"
    elif (
        free_energy is not None
        and max_free_energy is not None
        and math.isfinite(max_free_energy)
        and free_energy > max_free_energy
    ):
        rejection_reason = "high_ood_energy"

    if rejection_reason is None:
        prediction = "Cotton" if normalized_category == "cotton" else "Polyester"
        status = "Experimental Prediction"
    else:
        prediction = "Unknown"
        status = "Unknown / Needs Review"

    return {
        "prediction": prediction,
        "status": status,
        "confidence": top_prob,
        "topCategory": top_category,
        "probabilities": probabilities,
        "probabilityMargin": prob_margin,
        "normalizedEntropy": norm_entropy,
        "logitMargin": logit_margin,
        "freeEnergy": free_energy,
        "temperatureApplied": applied_temp,
        "rejectionReason": rejection_reason,
    }


def preprocess(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as opened:
        image = opened.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    array = np.transpose(array, (2, 0, 1))
    return np.expand_dims(array, axis=0).astype(np.float32)


def resolve_class_folder(test_dir: Path, material_name: str) -> Optional[Path]:
    direct = test_dir / material_name
    if direct.is_dir():
        return direct
    wanted = material_name.replace("_", "").replace(" ", "").lower()
    if test_dir.is_dir():
        for child in test_dir.iterdir():
            if child.is_dir():
                norm = child.name.replace("_", "").replace(" ", "").lower()
                if norm == wanted:
                    return child
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate material ONNX model separately across Cotton, Polyester, Denim, Silk, Viscose, and Wool."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META_PATH)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--limit-per-class", type=int, default=0, help="Optional max images per material folder (0 = all).")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Material ONNX model not found: {args.model}")
    if not args.meta.exists():
        raise FileNotFoundError(f"Material metadata not found: {args.meta}")

    metadata = json.loads(args.meta.read_text(encoding="utf-8"))
    classes = list(metadata["classes"])
    confidence_threshold = float(metadata.get("confidenceThreshold", DEFAULT_CONFIDENCE_THRESHOLD))
    temperature = float(metadata.get("temperature", DEFAULT_TEMPERATURE))
    min_prob_margin = float(metadata.get("minProbabilityMargin", DEFAULT_MIN_PROBABILITY_MARGIN))
    max_norm_entropy = float(metadata.get("maxNormalizedEntropy", DEFAULT_MAX_NORMALIZED_ENTROPY))
    min_logit_margin = float(metadata.get("minLogitMargin", DEFAULT_MIN_LOGIT_MARGIN))
    raw_max_energy = metadata.get("maxFreeEnergy")
    max_free_energy = float(raw_max_energy) if raw_max_energy is not None else None

    session = ort.InferenceSession(
        str(args.model),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    eval_materials = list(TARGET_EVAL_MATERIALS)
    for model_cls in classes:
        if model_cls not in eval_materials:
            eval_materials.append(model_cls)

    print("\n========== MATERIAL ONNX 6-MATERIAL & OOD EVALUATION ==========")
    print("Model:", args.model)
    print("Classes in ONNX:", classes)
    print("Test directory:", args.test_dir)
    print(
        f"Gate params: T={temperature}, minConf={confidence_threshold}, "
        f"minProbMargin={min_prob_margin}, maxEntropy={max_norm_entropy}, "
        f"minLogitMargin={min_logit_margin}, maxFreeEnergy={max_free_energy}"
    )

    per_material: Dict[str, Dict[str, Any]] = {}
    missing_ood: List[str] = []

    for material_name in eval_materials:
        is_supported = material_name in SUPPORTED_MATERIALS
        folder = resolve_class_folder(args.test_dir, material_name)
        if folder is None:
            per_material[material_name] = {
                "expectedBehavior": f"Accept {material_name}" if is_supported else "Reject as Unknown / Needs Review",
                "status": "not_evaluated_missing_folder",
                "imagesTested": 0,
            }
            if material_name in ("Denim", "Silk", "Viscose", "Wool"):
                missing_ood.append(material_name)
            print(f"\n[{material_name}] MISSING FOLDER under {args.test_dir}")
            continue

        images = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )
        if args.limit_per_class > 0:
            images = images[: args.limit_per_class]

        if not images:
            per_material[material_name] = {
                "expectedBehavior": f"Accept {material_name}" if is_supported else "Reject as Unknown / Needs Review",
                "status": "not_evaluated_no_images",
                "imagesTested": 0,
            }
            if material_name in ("Denim", "Silk", "Viscose", "Wool"):
                missing_ood.append(material_name)
            print(f"\n[{material_name}] NO IMAGES in {folder}")
            continue

        counts = {
            "acceptedCotton": 0,
            "acceptedPolyester": 0,
            "rejectedUnknown": 0,
        }
        rejection_reasons: Dict[str, int] = {}
        correct_decisions = 0

        for image_path in images:
            tensor = preprocess(image_path)
            logits = session.run([output_name], {input_name: tensor})[0][0]
            decision = evaluate_material_prediction(
                classes,
                logits,
                confidence_threshold=confidence_threshold,
                temperature=temperature,
                min_probability_margin=min_prob_margin,
                max_normalized_entropy=max_norm_entropy,
                min_logit_margin=min_logit_margin,
                max_free_energy=max_free_energy,
            )

            if decision["prediction"] == "Cotton":
                counts["acceptedCotton"] += 1
            elif decision["prediction"] == "Polyester":
                counts["acceptedPolyester"] += 1
            else:
                counts["rejectedUnknown"] += 1
                reason = decision["rejectionReason"] or "unknown"
                rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

            if is_supported and decision["prediction"] == material_name:
                correct_decisions += 1
            elif not is_supported and decision["prediction"] == "Unknown":
                correct_decisions += 1

        tested = len(images)
        entry: Dict[str, Any] = {
            "expectedBehavior": f"Accept {material_name}" if is_supported else "Reject as Unknown / Needs Review",
            "status": "evaluated",
            "imagesTested": tested,
            **counts,
            "correctDecisionCount": correct_decisions,
            "decisionRate": round(correct_decisions / tested, 4),
            "rejectionReasons": rejection_reasons,
        }
        if not is_supported:
            false_accepts = counts["acceptedCotton"] + counts["acceptedPolyester"]
            entry["oodFalseAcceptanceRate"] = round(false_accepts / tested, 4)

        per_material[material_name] = entry
        print(
            f"\n[{material_name}] tested={tested} | acceptedCotton={counts['acceptedCotton']} | "
            f"acceptedPolyester={counts['acceptedPolyester']} | rejectedUnknown={counts['rejectedUnknown']} | "
            f"decisionRate={entry['decisionRate']:.2%}"
        )
        if not is_supported:
            print(f"  OOD false-acceptance rate: {entry['oodFalseAcceptanceRate']:.2%}")
        if rejection_reasons:
            print(f"  Rejection reasons: {rejection_reasons}")

    ood_evaluated = [
        m for m in ("Denim", "Silk", "Viscose", "Wool")
        if per_material.get(m, {}).get("status") == "evaluated"
    ]
    summary = {
        "model": str(args.model),
        "testDir": str(args.test_dir),
        "oodValidationStatus": (
            "evaluated_on_provided_ood_folders"
            if len(ood_evaluated) == 4
            else "not_independently_validated_missing_ood_folders"
        ),
        "missingOodMaterials": missing_ood,
        "perMaterial": per_material,
    }

    print("\n========== PER-MATERIAL SUMMARY ==========")
    if len(ood_evaluated) < 4:
        print(
            "WARNING: OOD rejection accuracy is NOT independently validated; missing test folders for:",
            missing_ood,
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("Saved report:", args.output)


if __name__ == "__main__":
    main()

