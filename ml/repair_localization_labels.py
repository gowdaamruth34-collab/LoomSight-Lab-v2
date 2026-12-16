
import argparse
import shutil
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LABEL_ROOT = PROJECT_ROOT / "datasets" / "localization" / "labels"

SPLITS = ("train", "val", "test")

# Only repair extremely small boundary errors.
MAX_OVERFLOW = 0.00001
SAFETY_MARGIN = 0.000001


def repair_box(parts):
    class_id = int(parts[0])
    x, y, w, h = map(float, parts[1:])

    if not all(0 <= v <= 1 for v in (x, y, w, h)):
        raise ValueError("Coordinates outside normalized range")

    if w <= 0 or h <= 0:
        raise ValueError("Invalid box dimensions")

    left = x - w / 2
    right = x + w / 2
    top = y - h / 2
    bottom = y + h / 2

    overflow_x = max(0.0, -left, right - 1.0)
    overflow_y = max(0.0, -top, bottom - 1.0)

    if overflow_x == 0 and overflow_y == 0:
        return None

    if max(overflow_x, overflow_y) > MAX_OVERFLOW:
        raise ValueError(
            f"Large overflow: x={overflow_x:.9f}, "
            f"y={overflow_y:.9f}"
        )

    new_w = w
    new_h = h

    if overflow_x > 0:
        max_w = 2 * min(x, 1.0 - x)
        new_w = min(w, max_w - SAFETY_MARGIN)

    if overflow_y > 0:
        max_h = 2 * min(y, 1.0 - y)
        new_h = min(h, max_h - SAFETY_MARGIN)

    if new_w <= 0 or new_h <= 0:
        raise ValueError("Cannot safely repair box")

    new_values = (x, y, new_w, new_h)

    if not all(0 <= v <= 1 for v in new_values):
        raise ValueError("Repaired coordinates invalid")

    if x - new_w / 2 < 0 or x + new_w / 2 > 1:
        raise ValueError("Horizontal repair verification failed")

    if y - new_h / 2 < 0 or y + new_h / 2 > 1:
        raise ValueError("Vertical repair verification failed")

    return (
        f"{class_id} "
        f"{x:.8f} {y:.8f} {new_w:.8f} {new_h:.8f}"
    )


def inspect_file(path):
    original = path.read_text(encoding="utf-8")
    lines = original.splitlines()
    repaired_lines = []
    changed = False

    for number, line in enumerate(lines, start=1):
        parts = line.split()

        if not parts:
            repaired_lines.append(line)
            continue

        if len(parts) != 5:
            raise ValueError(f"Line {number}: not a YOLO box")

        try:
            replacement = repair_box(parts)
        except Exception as exc:
            raise ValueError(f"Line {number}: {exc}") from exc

        if replacement is not None:
            repaired_lines.append(replacement)
            changed = True
        else:
            repaired_lines.append(line)

    ending = "\n" if original.endswith("\n") else ""
    return original, "\n".join(repaired_lines) + ending, changed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply repairs after inspection",
    )
    args = parser.parse_args()

    if not LABEL_ROOT.is_dir():
        raise FileNotFoundError(LABEL_ROOT)

    candidates = []
    errors = []

    print("LOOMSIGHT LABEL REPAIR")
    print("Dataset:", LABEL_ROOT)
    print("Maximum permitted overflow:", MAX_OVERFLOW)
    print("Apply mode:", args.apply)

    for split in SPLITS:
        folder = LABEL_ROOT / split

        if not folder.is_dir():
            raise FileNotFoundError(folder)

        for path in sorted(folder.rglob("*.txt")):
            try:
                original, repaired, changed = inspect_file(path)

                if changed:
                    candidates.append((path, original, repaired))

            except Exception as exc:
                errors.append((path, str(exc)))

    print("\nFiles requiring tiny rounding repairs:", len(candidates))
    print("Files requiring manual review:", len(errors))

    for path, reason in errors:
        print("\nREVIEW:", path)
        print("Reason:", reason)

    if not args.apply:
        print("\nDRY RUN: No files changed.")
        print("If only tiny rounding errors were found, run:")
        print(
            r".\.venv\Scripts\python.exe "
            r"ml\repair_localization_labels.py --apply"
        )
        return

    if errors:
        print(
            "\nSTOPPED: Some annotations need review. "
            "No files have been modified."
        )
        return

    if not candidates:
        print("\nNo repairs necessary.")
        return

    backup_root = (
        PROJECT_ROOT / "datasets" / "localization" /
        "label_backups" /
        datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    # Back up every affected file before changing anything.
    for path, original, repaired in candidates:
        relative = path.relative_to(LABEL_ROOT)
        backup_path = backup_root / relative
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup_path)

    try:
        for path, original, repaired in candidates:
            path.write_text(repaired, encoding="utf-8")

    except Exception:
        # Restore all originals if a write fails.
        for path, original, repaired in candidates:
            relative = path.relative_to(LABEL_ROOT)
            backup_path = backup_root / relative
            if backup_path.exists():
                shutil.copy2(backup_path, path)
        raise

    print("\nREPAIR COMPLETE")
    print("Files repaired:", len(candidates))
    print("Original annotations backed up to:", backup_root)
    print("All larger errors were left untouched.")


if __name__ == "__main__":
    main()
