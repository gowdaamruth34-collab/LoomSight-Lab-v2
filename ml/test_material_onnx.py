
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "material_classifier.onnx"
META_PATH = ROOT / "models" / "material_classifier.meta.json"
TEST_DIR = ROOT / "datasets" / "material_raw" / "extracted" / "test"

IMAGE_SIZE = (224, 224)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def preprocess(image_path: Path) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)

    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    array = np.transpose(array, (2, 0, 1))

    return np.expand_dims(array, axis=0).astype(np.float32)


def main():
    with META_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    classes = metadata["classes"]
    threshold = float(metadata.get("confidenceThreshold", 0.65))

    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    print("\n========== MATERIAL ONNX REAL-IMAGE TEST ==========")
    print("Model:", MODEL_PATH.name)
    print("Classes:", classes)
    print("Confidence threshold:", threshold)

    total = 0
    correct = 0
    low_confidence = 0

    for actual_class in classes:
        folder = TEST_DIR / actual_class

        if not folder.is_dir():
            print(f"\nMISSING FOLDER: {actual_class}")
            continue

        images = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )

        if not images:
            print(f"\nNO IMAGES: {actual_class}")
            continue

        image_path = images[0]
        tensor = preprocess(image_path)

        logits = session.run(
            [output_name],
            {input_name: tensor},
        )[0][0]

        shifted = logits - np.max(logits)
        probabilities = np.exp(shifted) / np.sum(np.exp(shifted))

        predicted_index = int(np.argmax(probabilities))
        predicted_class = classes[predicted_index]
        confidence = float(probabilities[predicted_index])

        is_correct = predicted_class == actual_class
        accepted = confidence >= threshold

        total += 1
        correct += int(is_correct)
        low_confidence += int(not accepted)

        print(f"\nActual:      {actual_class}")
        print(f"Predicted:   {predicted_class}")
        print(f"Confidence:  {confidence:.2%}")
        print(f"Threshold:   {'PASS' if accepted else 'LOW CONFIDENCE'}")
        print(f"Prediction:  {'CORRECT' if is_correct else 'INCORRECT'}")
        print(f"Image:       {image_path.name}")

    print("\n========== SUMMARY ==========")
    print("Images tested:", total)
    print("Correct predictions:", correct)
    print("Incorrect predictions:", total - correct)
    print("Low-confidence predictions:", low_confidence)

    if total:
        print("Sample accuracy:", f"{correct / total:.2%}")

    print("\nONNX real-image test completed.")


if __name__ == "__main__":
    main()
