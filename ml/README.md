# LoomSight Lab — Python Training & Condition-Aware Evaluation Suite

Reproducible deep learning pipeline for:
**"Lightweight Deep Learning Technique for Textile Fabric Defect Classification Under Varying Image Conditions"**

## 1. Where to Place Downloaded Datasets (Windows & Linux)

Extract downloaded archives inside `datasets/raw/`:

```text
datasets/
  raw/
    aitex/                 # AITEX Fabric Image Database
      NODefect_images/     # nnnn_000_ff.png (4096x256 defect-free strips)
      Defect_images/       # nnnn_ddd_ff.png (4096x256 defect strips, codes 002..036)
      Mask_images/         # nnnn_ddd_ff_mask.png (binary defect masks for localization)
    fabric_anomaly/        # Kaggle / Roboflow Fabric Anomaly Recognition
      ...                  # Supports MVTec-style (train/good, test/<cls>, ground_truth/),
                           # YOLO detection (data.yaml + images/ + labels/), or class folders
  material/                # Separate real fabric fiber dataset (ONLY when collected)
    cotton/
    polyester/
    cotton_polyester_blend/
    unknown/
```

Running `python ml/prepare_public_datasets.py` automatically detects your downloaded formats, maps **only genuinely present defect classes**, extracts masked tiles without normal-region label noise, records `datasets/source_groups.json` for leakage prevention, and builds `datasets/localization/` strictly from genuine `Mask_images/`, `ground_truth/`, or YOLO `.txt` labels.

## 2. Reproducible Windows CMD Workflow

```bat
:: 1. Create and activate Python virtual environment
python -m venv .venv
.venv\Scripts\activate.bat

:: 2. Install dependencies
python -m pip install --upgrade pip
pip install -r ml\requirements.txt

:: 3. Inspect & normalize AITEX + Fabric Anomaly Recognition into datasets\defects & datasets\localization
python ml\prepare_public_datasets.py --clean --seed 42

:: 4. Audit, deduplicate (SHA-256 + dHash), and create leakage-free grouped splits
python ml\prepare_dataset.py --dataset datasets\defects --seed 42

:: 5. Train MobileNetV2 & MobileNetV3Small (Standard vs Condition-Aware) and export models\defect_classifier_cond.onnx
python ml\train_classifier.py --manifest datasets\manifest.json --architectures MobileNetV2 MobileNetV3Small --epochs 20 --seed 42

:: 6. Train YOLOv8n defect localizer (only if datasets\localization\labels has genuine annotations) and export models\defect_localizer.onnx
python ml\train_localizer.py --data datasets\localization\data.yaml --epochs 30 --imgsz 320 --seed 42

:: 7. Optional: Train material classifier (ONLY after collecting cotton / polyester / blend photos in datasets\material\)
python ml\train_material.py --dataset datasets\material --epochs 20 --seed 42

:: 8. Evaluate under Standard vs Varying Image Conditions and write models\experiment_results.json
python ml\evaluate_conditions.py --manifest datasets\manifest.json --seed 42
```

All exported `.onnx` and `.meta.json` files are written to `models/` (or can be uploaded directly into LoomSight Lab via the **Models** tab).

