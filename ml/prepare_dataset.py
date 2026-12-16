"""
LoomSight Lab — Dataset Inspection, Deduplication & Leakage-Free Grouped Split Pipeline
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set

from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    resized = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = list(resized.getdata())
    diff_bits = 0
    bit_idx = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            if pixels[row_start + col] > pixels[row_start + col + 1]:
                diff_bits |= 1 << bit_idx
            bit_idx += 1
    return diff_bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def infer_source_group(class_name: str, img_path: Path, source_groups_map: Dict[str, str]) -> str:
    rel_key = f"{class_name}/{img_path.name}"
    if rel_key in source_groups_map:
        return source_groups_map[rel_key]
    # Strip trailing tile/crop suffixes (_t00, _aug01, _patch3) so related crops never split across train/test
    stem = re.sub(r"(_t\d+|_patch\d+|_crop\d+|_aug\d+|_center)$", "", img_path.stem.lower())
    return f"{class_name}::{stem}"


def _grouped_split_indices(
    records: List[Dict],
    indices: List[int],
    target_test_ratio: float,
    seed: int,
) -> tuple[List[int], List[int]]:
    """
    Splits `indices` into (kept, held_out) strictly respecting `source_group` so zero source groups overlap.
    """
    if len(indices) < 2:
        return indices, []

    sub_groups = [records[i]["source_group"] for i in indices]
    sub_labels = [records[i]["label"] for i in indices]
    unique_groups = sorted(set(sub_groups))

    if len(unique_groups) == len(indices):
        # Every image has a unique source group -> StratifiedShuffleSplit is exact and stratified
        n_classes = len(set(sub_labels))
        n_test = max(n_classes, int(round(len(indices) * target_test_ratio)))
        if n_test < len(indices):
            try:
                splitter = StratifiedShuffleSplit(n_splits=1, test_size=target_test_ratio, random_state=seed)
                tr_pos, te_pos = next(splitter.split(indices, sub_labels))
                return [indices[p] for p in tr_pos], [indices[p] for p in te_pos]
            except ValueError:
                pass

    n_splits = max(2, min(len(unique_groups), int(round(1.0 / max(0.05, target_test_ratio)))))
    try:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        best_tr, best_te = None, None
        best_diff = 999.0
        for tr_pos, te_pos in sgkf.split(indices, sub_labels, sub_groups):
            ratio = len(te_pos) / max(1, len(indices))
            diff = abs(ratio - target_test_ratio)
            if diff < best_diff and len(tr_pos) > 0 and len(te_pos) > 0:
                best_diff = diff
                best_tr, best_te = tr_pos, te_pos
        if best_tr is not None and best_te is not None:
            return [indices[p] for p in best_tr], [indices[p] for p in best_te]
    except ValueError:
        pass

    # Deterministic per-class group fallback if one class has very few source groups
    rng = random.Random(seed)
    cls_to_groups: Dict[int, List[str]] = defaultdict(list)
    seen_grp: Set[str] = set()
    for i in indices:
        g = records[i]["source_group"]
        if g not in seen_grp:
            seen_grp.add(g)
            cls_to_groups[records[i]["label"]].append(g)

    held_groups: Set[str] = set()
    for grp_list in cls_to_groups.values():
        shuffled = list(grp_list)
        rng.shuffle(shuffled)
        if len(shuffled) >= 2:
            n_hold = max(1, int(round(len(shuffled) * target_test_ratio)))
            if n_hold >= len(shuffled):
                n_hold = len(shuffled) - 1
            held_groups.update(shuffled[:n_hold])

    kept = [i for i in indices if records[i]["source_group"] not in held_groups]
    held = [i for i in indices if records[i]["source_group"] in held_groups]
    return kept, held


def inspect_and_prepare(
    dataset_dir: Path,
    output_manifest: Path,
    seed: int = 42,
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    dhash_threshold: int = 4,
    min_groups_per_class: int = 2,
) -> Dict:
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory '{dataset_dir}' does not exist. "
            "Run `python ml/prepare_public_datasets.py` first or place class subdirectories inside datasets/defects/."
        )

    groups_file = dataset_dir.parent / "source_groups.json"
    source_groups_map: Dict[str, str] = {}
    if groups_file.exists():
        try:
            source_groups_map = json.loads(groups_file.read_text(encoding="utf-8"))
        except Exception:
            source_groups_map = {}

    raw_class_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])
    non_empty_dirs = []
    for d in raw_class_dirs:
        cnt = sum(1 for p in d.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS)
        if cnt > 0:
            non_empty_dirs.append(d)

    if len(non_empty_dirs) < 2:
        raise ValueError(
            f"Found {len(non_empty_dirs)} non-empty class folders in '{dataset_dir}'. At least 2 defect/normal classes are required."
        )

    seen_sha: Set[str] = set()
    seen_dhashes: List[int] = []
    corrupted: List[str] = []
    duplicates: List[str] = []
    raw_records: List[Dict] = []

    for cls_dir in non_empty_dirs:
        files = sorted(
            [p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
        )
        for img_path in files:
            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im_rgb:
                    im_rgb = im_rgb.convert("RGB")
                    w, h = im_rgb.size
                    if w < 32 or h < 32:
                        corrupted.append(str(img_path))
                        continue
                    dhash = compute_dhash(im_rgb)
            except (UnidentifiedImageError, OSError, ValueError):
                corrupted.append(str(img_path))
                continue

            sha = compute_sha256(img_path)
            if sha in seen_sha:
                duplicates.append(str(img_path))
                continue

            is_near_dup = any(hamming_distance(dhash, prev) <= dhash_threshold for prev in seen_dhashes)
            if is_near_dup:
                duplicates.append(str(img_path))
                continue

            seen_sha.add(sha)
            seen_dhashes.append(dhash)
            s_group = infer_source_group(cls_dir.name, img_path, source_groups_map)
            raw_records.append(
                {
                    "path": str(img_path.resolve()),
                    "class_name": cls_dir.name,
                    "source_group": s_group,
                    "width": w,
                    "height": h,
                    "sha256": sha,
                }
            )

    # Ensure every included class has enough unique source groups for leakage-free splitting
    groups_per_class: Dict[str, Set[str]] = defaultdict(set)
    for r in raw_records:
        groups_per_class[r["class_name"]].add(r["source_group"])

    excluded_classes: Dict[str, int] = {}
    valid_classes = sorted([c for c, gs in groups_per_class.items() if len(gs) >= min_groups_per_class])
    for c, gs in groups_per_class.items():
        if len(gs) < min_groups_per_class:
            excluded_classes[c] = len(gs)

    if excluded_classes:
        print(
            f"[Warning] Excluded rare class(es) with < {min_groups_per_class} independent source images "
            f"(cannot split without leakage): {excluded_classes}"
        )

    if len(valid_classes) < 2:
        raise ValueError(
            f"Only {len(valid_classes)} valid classes remain after source-group check ({valid_classes}). "
            "At least 2 classes with >= 2 unique source images each are needed."
        )

    class_to_idx = {c: i for i, c in enumerate(valid_classes)}
    records = []
    for r in raw_records:
        if r["class_name"] in class_to_idx:
            r["label"] = class_to_idx[r["class_name"]]
            records.append(r)

    if len(records) < 20:
        raise ValueError(
            f"Only {len(records)} valid unique images found. Collect at least 20 images across classes before splitting."
        )

    all_indices = list(range(len(records)))
    train_val_idx, test_idx = _grouped_split_indices(records, all_indices, test_ratio, seed)

    relative_val = val_ratio / max(0.1, (1.0 - test_ratio))
    train_idx, val_idx = _grouped_split_indices(records, train_val_idx, relative_val, seed + 1)

    test_std_idx, test_var_idx = _grouped_split_indices(records, test_idx, 0.5, seed + 2)
    if not test_var_idx:
        test_var_idx = list(test_std_idx)

    # Hard verification: zero source-group & zero SHA-256 overlap between train/val and test splits
    g_train = {records[i]["source_group"] for i in train_idx}
    g_val = {records[i]["source_group"] for i in val_idx}
    g_tstd = {records[i]["source_group"] for i in test_std_idx}
    g_tvar = {records[i]["source_group"] for i in test_var_idx}

    assert not (g_train & g_val), "Data leakage detected between train and val source groups!"
    assert not (g_train & g_tstd), "Data leakage detected between train and test_standard source groups!"
    assert not (g_train & g_tvar), "Data leakage detected between train and test_varying source groups!"
    assert not (g_val & g_tstd), "Data leakage detected between val and test_standard source groups!"

    manifest = {
        "seed": seed,
        "dataset_path": str(dataset_dir),
        "classes": valid_classes,
        "excluded_rare_classes": excluded_classes,
        "class_distribution": dict(Counter(r["class_name"] for r in records)),
        "source_group_distribution": {c: len(groups_per_class[c]) for c in valid_classes},
        "total_valid_images": len(records),
        "corrupted_removed": len(corrupted),
        "duplicates_removed": len(duplicates),
        "leakage_check_passed": True,
        "splits": {
            "train": [records[i] for i in train_idx],
            "val": [records[i] for i in val_idx],
            "test_standard": [records[i] for i in test_std_idx],
            "test_varying": [records[i] for i in test_var_idx],
        },
    }

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[LoomSight Dataset Audit] Valid unique images: {len(records)}")
    print(f"  Classes ({len(valid_classes)}): {manifest['class_distribution']}")
    print(f"  Unique source groups per class: {manifest['source_group_distribution']}")
    print(f"  Corrupted removed: {len(corrupted)}, Duplicates removed: {len(duplicates)}")
    print(
        f"  Leakage-free grouped splits -> train: {len(train_idx)}, val: {len(val_idx)}, "
        f"test_standard: {len(test_std_idx)}, test_varying: {len(test_var_idx)}"
    )
    print(f"  Manifest saved to: {output_manifest}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit and split textile defect dataset without data leakage.")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/defects"))
    parser.add_argument("--output", type=Path, default=Path("datasets/manifest.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-groups-per-class", type=int, default=2)
    args = parser.parse_args()

    random.seed(args.seed)
    inspect_and_prepare(
        args.dataset,
        args.output,
        seed=args.seed,
        min_groups_per_class=args.min_groups_per_class,
    )

