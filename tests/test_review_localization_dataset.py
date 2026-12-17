import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml
from PIL import Image, ImageDraw, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
import export_reviewed_localization as exporter
import review_localization_dataset as reviewer
import train_localizer


class FakeWidget:
    instances = []

    def __init__(self, parent=None, **options):
        self.parent = parent
        self.options = options
        self.pack_options = {}
        self.bindings = {}
        self.text = ""
        type(self).instances.append(self)

    def pack(self, **options):
        self.pack_options.update(options)

    def bind(self, event, callback):
        self.bindings[event] = callback

    def configure(self, **options):
        self.options.update(options)
        if "text" in options:
            self.text = options["text"]

    def winfo_width(self):
        return 1000

    def winfo_height(self):
        return 560


class FakeCanvas(FakeWidget):
    pass


class FakeNotebook(FakeWidget):
    def __init__(self, parent=None, **options):
        super().__init__(parent, **options)
        self.tabs = []

    def add(self, child, text):
        self.tabs.append((child, text))

    def select(self):
        return ""


class FakeStringVar:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class FakeRoot(FakeWidget):
    def __init__(self):
        super().__init__()
        self.scheduled = []

    def title(self, value):
        self.title_value = value

    def geometry(self, value):
        self.geometry_value = value

    def minsize(self, width, height):
        self.minimum_size = (width, height)

    def resizable(self, width, height):
        self.resizable_value = (width, height)

    def after_idle(self, callback):
        self.scheduled.append(callback)
        return len(self.scheduled)


class ReviewerUiTests(unittest.TestCase):
    def make_app(self, version="v999"):
        FakeWidget.instances = []
        FakeCanvas.instances = []
        ttk = types.ModuleType("tkinter.ttk")
        ttk.Frame = FakeWidget
        ttk.Label = FakeWidget
        ttk.LabelFrame = FakeWidget
        ttk.Button = FakeWidget
        ttk.Combobox = FakeWidget
        ttk.Notebook = FakeNotebook

        tkinter = types.ModuleType("tkinter")
        tkinter.ttk = ttk
        tkinter.Canvas = FakeCanvas
        tkinter.StringVar = FakeStringVar
        root = FakeRoot()

        with patch.dict(
            sys.modules,
            {"tkinter": tkinter, "tkinter.ttk": ttk},
        ), patch.object(reviewer, "latest_events", return_value={}):
            app = reviewer.ReviewApplication(
                root,
                version,
                "Test Reviewer",
                [],
                [],
                [],
            )
        return app, root

    @staticmethod
    def button(app, text, occurrence=0):
        matches = [
            widget
            for widget in FakeWidget.instances
            if widget.options.get("text") == text
            and callable(widget.options.get("command"))
        ]
        return matches[occurrence]

    @staticmethod
    def annotation_item(class_id=1, class_name="hole"):
        box = {
            "class_id": class_id,
            "class_name": class_name,
            "line_number": 1,
            "cx": 0.5,
            "cy": 0.5,
            "width": 0.2,
            "height": 0.2,
        }
        record = {
            "image_id": "train/sample.jpg",
            "label_path": Path("sample.txt"),
            "source_image": Path("sample-source.jpg"),
            "source_filename": "sample-source.jpg",
            "source_group": f"fa::{class_name}::sample-source.jpg",
            "image_sha256": "image-hash",
            "label_sha256": "label-hash",
            "source_sha256": "source-hash",
            "split": "train",
            "width": 640,
            "height": 640,
            "boxes": [box],
        }
        return {
            "annotation_id": "annotation-1",
            "record": record,
            "box": box,
        }

    @staticmethod
    def duplicate_case(exact_sha256=False):
        def image(image_id, filename, split):
            return {
                "image_id": image_id,
                "source_filename": filename,
                "source_image": Path(filename),
                "source_group": f"fa::Hole::{filename}",
                "source_sha256": "same-sha" if exact_sha256 else f"{filename}-hash",
                "image_sha256": "same-img-sha" if exact_sha256 else f"{filename}-img-hash",
                "source_dhash": "0011223344556677",
                "split": split,
            }

        return {
            "pair_id": "pair-1",
            "left": image("train/left.jpg", "left.jpg", "train"),
            "right": image("test/right.jpg", "right.jpg", "test"),
            "match_reasons": ["sha256_exact"] if exact_sha256 else ["dhash_near_duplicate"],
            "exact_sha256": exact_sha256,
            "dhash_distance": 0 if exact_sha256 else 2,
        }

    def test_three_classes_controls_tabs_and_responsive_image_fit(self):
        self.assertEqual(reviewer.TARGET_CLASSES, ("broken_end", "hole", "oil_spot"))
        app, root = self.make_app()
        self.assertEqual(app.target_classes, ("broken_end", "hole", "oil_spot"))
        texts = {
            widget.options.get("text")
            for widget in FakeWidget.instances
            if callable(widget.options.get("command"))
        }
        self.assertTrue(
            {
                "Previous",
                "Next",
                "Correct",
                "Incorrect: Use Replacement Box",
                "Reassign Class",
                "Incorrect: Remove Annotation",
                "Uncertain",
                "Add Missing Box",
                "Clear Draft",
                "Remove Added Box",
                "Previous pair",
                "Next pair",
                "Same Scene",
                "Different Scenes",
            }.issubset(texts)
        )
        self.assertIn("Duplicate Review", [text for _, text in app.tabs.tabs])
        self.assertEqual(root.resizable_value, (True, True))
        self.assertGreaterEqual(root.minimum_size[0], 800)
        self.assertTrue(
            any(widget.pack_options.get("side") == "bottom" for widget in FakeWidget.instances)
        )
        canvases = [widget for widget in FakeCanvas.instances]
        self.assertEqual(len(canvases), 4)
        self.assertTrue(
            all(
                widget.pack_options.get("fill") == "both"
                and widget.pack_options.get("expand") is True
                for widget in canvases
            )
        )

        first = self.annotation_item()
        second = dict(first, annotation_id="annotation-2")
        app.annotations = [first, second]
        app.annotation_index = 0
        app.render_annotation = Mock()
        self.button(app, "Next").options["command"]()
        self.assertEqual(app.annotation_index, 1)
        self.button(app, "Previous").options["command"]()
        self.assertEqual(app.annotation_index, 0)

        app.cases = [self.duplicate_case(), dict(self.duplicate_case(), pair_id="pair-2")]
        app.duplicate_index = 0
        app.render_duplicate = Mock()
        self.button(app, "Next pair").options["command"]()
        self.assertEqual(app.duplicate_index, 1)
        self.button(app, "Previous pair").options["command"]()
        self.assertEqual(app.duplicate_index, 0)

        fitted, _scale = reviewer.fit_image(Image.new("RGB", (1600, 1200)), (420, 300))
        self.assertLessEqual(fitted.width, 420)
        self.assertLessEqual(fitted.height, 300)

    def test_annotation_decisions_and_class_reassignment_save_immediately(self):
        actions = (
            ("Correct", "correct", "keep", "hole", None),
            ("Incorrect: Use Replacement Box", "incorrect", "replace", "hole", None),
            ("Incorrect: Use Replacement Box", "incorrect", "replace", "broken_end", "broken_end"),
            ("Reassign Class", "incorrect", "reassign", "hole", "hole"),
            ("Incorrect: Remove Annotation", "incorrect", "remove", "hole", None),
            ("Uncertain", "uncertain", "undecided", "hole", None),
        )
        for text, decision, resolution, target_class, expected_reassigned in actions:
            with self.subTest(button=text, target_class=target_class):
                app, _root = self.make_app()
                orig_cid, orig_name = (2, "oil_spot") if resolution == "reassign" else (1, "hole")
                item = self.annotation_item(class_id=orig_cid, class_name=orig_name)
                app.annotations = [item]
                app.annotation_index = 0
                app.annotation_events = {}
                app.pending_box = (
                    {"cx": 0.45, "cy": 0.55, "width": 0.1, "height": 0.12}
                    if resolution == "replace"
                    else None
                )
                app.pending_boxes = {}
                app.target_class.set(target_class)
                app.render_annotation = Mock()
                saved = {
                    "annotation_id": item["annotation_id"],
                    "revision": 1,
                    "decision": decision,
                    "resolution": resolution,
                }
                with patch.object(reviewer, "append_event", return_value=saved) as append:
                    self.button(app, text).options["command"]()

                event = append.call_args.args[2]
                self.assertEqual(event["decision"], decision)
                self.assertEqual(event["resolution"], resolution)
                self.assertEqual(event["original_coordinates"]["width"], 0.2)
                self.assertEqual(event["corrected_class_name"], expected_reassigned)
                self.assertEqual(append.call_count, 1)
                self.assertEqual(app.annotation_feedback.text, "Saved revision 1.")

    def test_add_and_remove_missing_box_decisions(self):
        app, _root = self.make_app()
        item = self.annotation_item(class_id=2, class_name="oil_spot")
        app.annotations = [item]
        app.annotation_index = 0
        app.pending_box = {"cx": 0.3, "cy": 0.4, "width": 0.15, "height": 0.2}
        app.target_class.set("hole")
        app.render_annotation = Mock()

        def fake_append(_version, _reviewer, ev, **_kwargs):
            return {**ev, "revision": 1, "reviewer": "Test Reviewer"}

        with patch.object(reviewer, "append_event", side_effect=fake_append) as append:
            self.button(app, "Add Missing Box").options["command"]()

        added_ev = append.call_args.args[2]
        self.assertTrue(append.call_args.kwargs["added"])
        self.assertEqual(added_ev["decision"], "add")
        self.assertEqual(added_ev["class_name"], "hole")
        self.assertEqual(added_ev["class_id"], 1)
        added_id = added_ev["added_annotation_id"]
        self.assertIn(added_id, app.added_events)

        app.selected_added_box.set(f"{added_id} (hole)")
        with patch.object(reviewer, "append_event", side_effect=fake_append) as append:
            self.button(app, "Remove Added Box").options["command"]()
        rm_ev = append.call_args.args[2]
        self.assertTrue(append.call_args.kwargs["added"])
        self.assertEqual(rm_ev["decision"], "remove")
        self.assertEqual(rm_ev["added_annotation_id"], added_id)

    def test_save_failure_is_visible_and_does_not_advance(self):
        app, _root = self.make_app()
        first = self.annotation_item()
        second = dict(first, annotation_id="annotation-2")
        app.annotations = [first, second]
        app.annotation_index = 0
        app.annotation_events = {}
        app.pending_box = None
        app.pending_boxes = {}
        app.render_annotation = Mock()

        with patch.object(
            reviewer, "append_event", side_effect=OSError("disk full")
        ):
            self.button(app, "Uncertain").options["command"]()

        self.assertEqual(app.annotation_index, 0)
        self.assertIn("Save failed: disk full", app.annotation_feedback.text)
        app.render_annotation.assert_not_called()

    def test_duplicate_decisions_save_immediately_and_block_different_scenes_on_exact_sha(self):
        decisions = (
            ("Same Scene", "same_scene"),
            ("Different Scenes", "different_scenes"),
            ("Uncertain", "uncertain"),
        )
        for text, decision in decisions:
            with self.subTest(button=text):
                app, _root = self.make_app()
                app.cases = [self.duplicate_case(exact_sha256=False)]
                app.duplicate_index = 0
                app.duplicate_events = {}
                app.group_split.set("train")
                app.render_duplicate = Mock()
                with patch.object(
                    reviewer,
                    "append_event",
                    return_value={"pair_id": "pair-1", "revision": 1},
                ) as append:
                    occurrence = -1 if text == "Uncertain" else 0
                    self.button(app, text, occurrence).options["command"]()

                event = append.call_args.args[2]
                self.assertEqual(event["decision"], decision)
                self.assertTrue(append.call_args.kwargs["duplicate"])
                self.assertEqual(app.duplicate_feedback.text, "Saved revision 1.")

        app, _root = self.make_app()
        app.cases = [self.duplicate_case(exact_sha256=True)]
        app.duplicate_index = 0
        app.duplicate_events = {}
        app.render_duplicate = Mock()
        with patch.object(reviewer, "append_event") as append:
            self.button(app, "Different Scenes").options["command"]()
        append.assert_not_called()
        self.assertIn("Exact SHA-256 duplicates", app.duplicate_feedback.text)

    def test_duplicate_save_failure_does_not_advance(self):
        app, _root = self.make_app()
        app.cases = [
            self.duplicate_case(),
            dict(self.duplicate_case(), pair_id="pair-2"),
        ]
        app.duplicate_index = 0
        app.duplicate_events = {}
        app.group_split.set("train")
        app.render_duplicate = Mock()

        with patch.object(
            reviewer, "append_event", side_effect=OSError("disk full")
        ):
            self.button(app, "Different Scenes").options["command"]()

        self.assertEqual(app.duplicate_index, 0)
        self.assertIn("Save failed: disk full", app.duplicate_feedback.text)
        app.render_duplicate.assert_not_called()


class DuplicateAndExportWorkflowTests(unittest.TestCase):
    @staticmethod
    def _make_pattern_image(path: Path, seed_offset: int, near_copy_from: Path = None):
        if near_copy_from is not None:
            with Image.open(near_copy_from) as opened:
                img = opened.copy()
                img.putpixel((2, 2), (10, 20, 30))
                img.save(path)
                return
        img = Image.new("RGB", (64, 64), (30 + seed_offset * 30, 40, 50))
        draw = ImageDraw.Draw(img)
        if seed_offset == 0:
            draw.rectangle((4, 4, 30, 60), fill=(220, 220, 220))
        elif seed_offset == 1:
            draw.ellipse((12, 12, 52, 52), fill=(240, 80, 80))
        elif seed_offset == 2:
            draw.polygon([(8, 56), (32, 8), (56, 56)], fill=(60, 210, 90))
        else:
            draw.line((0, 0, 63, 63), fill=(250, 250, 250), width=6)
        img.save(path)

    def test_cross_split_sha256_and_dhash_duplicate_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_train_orig = root / "train_a.png"
            img_val_exact = root / "val_a_copy.png"
            img_test_near = root / "test_a_near.png"
            img_val_distinct = root / "val_b.png"

            self._make_pattern_image(img_train_orig, 0)
            img_val_exact.write_bytes(img_train_orig.read_bytes())
            self._make_pattern_image(img_test_near, 0, near_copy_from=img_train_orig)
            self._make_pattern_image(img_val_distinct, 2)

            def make_rec(image_id, split, img_path, group):
                with Image.open(img_path) as opened:
                    dh = reviewer.compute_dhash(opened)
                sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
                return {
                    "split": split,
                    "image_id": image_id,
                    "image_path": img_path,
                    "label_path": img_path.with_suffix(".txt"),
                    "source_image": img_path,
                    "source_group": group,
                    "source_filename": img_path.name,
                    "width": 64,
                    "height": 64,
                    "boxes": [],
                    "image_sha256": sha,
                    "source_sha256": sha,
                    "image_dhash": dh,
                    "source_dhash": dh,
                }

            records = [
                make_rec("train/train_a.png", "train", img_train_orig, "g1"),
                make_rec("val/val_a_copy.png", "val", img_val_exact, "g2"),
                make_rec("test/test_a_near.png", "test", img_test_near, "g3"),
                make_rec("val/val_b.png", "val", img_val_distinct, "g4"),
            ]

            cases, issues = reviewer.build_duplicate_cases(
                records, known_pairs=(), dhash_threshold=4, include_hash_duplicates=True
            )
            self.assertEqual(issues, [])
            by_pair = {
                frozenset((case["left"]["image_id"], case["right"]["image_id"])): case
                for case in cases
            }
            exact_key = frozenset(("train/train_a.png", "val/val_a_copy.png"))
            self.assertIn(exact_key, by_pair)
            self.assertTrue(by_pair[exact_key]["exact_sha256"])
            self.assertIn("sha256_exact", by_pair[exact_key]["match_reasons"])

            near_key = frozenset(("train/train_a.png", "test/test_a_near.png"))
            self.assertIn(near_key, by_pair)
            self.assertIn("dhash_near_duplicate", by_pair[near_key]["match_reasons"])

            distinct_key = frozenset(("train/train_a.png", "val/val_b.png"))
            self.assertNotIn(distinct_key, by_pair)

    def test_end_to_end_three_class_export_and_train_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            class_names = ["broken_end", "hole", "oil_spot"]
            records = []
            annotations = []
            specs = [
                ("train", "be1.png", 0, "broken_end", "0 0.5 0.5 0.2 0.2\n", 0),
                ("train", "oil1.png", 2, "oil_spot", "2 0.4 0.4 0.2 0.2\n", 1),
                ("val", "hole1.png", 1, "hole", "1 0.5 0.5 0.3 0.3\n", 2),
                ("val", "oil2.png", 2, "oil_spot", "2 0.6 0.6 0.2 0.2\n", 3),
                ("test", "be2.png", 0, "broken_end", "0 0.5 0.5 0.25 0.25\n", 0),  # exact sha256 dup of train/be1!
                ("test", "hole2.png", 1, "hole", "1 0.45 0.45 0.2 0.2\n", 2),
            ]
            # Wait: give test/be2 pattern 3 (distinct) or duplicate test/oil3 -> test exact dup!
            # Let's include an exact sha256 copy of train/be1 in val or test AND keep all 3 splits non-empty:
            specs[4] = ("test", "be2.png", 0, "broken_end", "0 0.5 0.5 0.25 0.25\n", 0)
            # Keep train, val, test non-empty by adding one more distinct test image:
            specs.append(("train", "be3.png", 0, "broken_end", "0 0.5 0.5 0.2 0.2\n", 4))

            for split, name, cid, cname, label_txt, pat in specs:
                img_path = root / f"{split}_{name}"
                lbl_path = root / f"{split}_{name}.txt"
                if pat == 4:
                    # distinct pattern for be3
                    img = Image.new("RGB", (64, 64), (10, 120, 200))
                    ImageDraw.Draw(img).rectangle((10, 20, 50, 40), fill=(255, 255, 255))
                    img.save(img_path)
                else:
                    self._make_pattern_image(img_path, pat)
                lbl_path.write_text(label_txt, encoding="utf-8")
                parts = label_txt.strip().split()
                box = {
                    "class_id": cid,
                    "class_name": cname,
                    "cx": float(parts[1]),
                    "cy": float(parts[2]),
                    "width": float(parts[3]),
                    "height": float(parts[4]),
                    "line_number": 1,
                }
                with Image.open(img_path) as opened:
                    dh = reviewer.compute_dhash(opened)
                sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
                lbl_sha = hashlib.sha256(lbl_path.read_bytes()).hexdigest()
                rec = {
                    "split": split,
                    "image_id": f"{split}/{name}",
                    "image_path": img_path,
                    "label_path": lbl_path,
                    "source_image": img_path,
                    "source_group": f"grp::{split}::{name}",
                    "source_filename": name,
                    "width": 64,
                    "height": 64,
                    "boxes": [box],
                    "image_sha256": sha,
                    "label_sha256": lbl_sha,
                    "source_sha256": sha,
                    "image_dhash": dh,
                    "source_dhash": dh,
                }
                records.append(rec)
                annotations.append({
                    "annotation_id": reviewer.annotation_id(rec["image_id"], box),
                    "record": rec,
                    "box": box,
                })

            cases, issues = reviewer.build_duplicate_cases(
                records, known_pairs=(), dhash_threshold=4, include_hash_duplicates=True
            )
            self.assertEqual(issues, [])
            # train/be1 & test/be2 share pattern 0 (exact sha256) AND val/hole1 & test/hole2 share pattern 2
            self.assertGreaterEqual(len(cases), 2)

            annotation_events = {}
            for item in annotations:
                rec = item["record"]
                box = item["box"]
                base = {
                    "annotation_id": item["annotation_id"],
                    "image_id": rec["image_id"],
                    "label_path": reviewer.relative_path(rec["label_path"]),
                    "source_path": reviewer.relative_path(rec["source_image"]),
                    "source_filename": rec["source_filename"],
                    "source_group": rec["source_group"],
                    "image_sha256": rec["image_sha256"],
                    "label_sha256": rec["label_sha256"],
                    "source_sha256": rec["source_sha256"],
                    "split": rec["split"],
                    "class_id": box["class_id"],
                    "class_name": box["class_name"],
                    "line_number": box["line_number"],
                    "original_coordinates": reviewer.coordinates(box),
                    "reviewer": "Human Reviewer",
                }
                if rec["image_id"] == "train/oil1.png":
                    # Reassign mislabeled dark hole from oil_spot -> hole
                    annotation_events[item["annotation_id"]] = {
                        **base,
                        "decision": "incorrect",
                        "resolution": "reassign",
                        "corrected_coordinates": None,
                        "corrected_class_id": 1,
                        "corrected_class_name": "hole",
                    }
                else:
                    annotation_events[item["annotation_id"]] = {
                        **base,
                        "decision": "correct",
                        "resolution": "keep",
                        "corrected_coordinates": None,
                        "corrected_class_id": None,
                        "corrected_class_name": None,
                    }

            # Add missing oil_spot box onto train/be3.png
            be3_rec = next(r for r in records if r["image_id"] == "train/be3.png")
            added_events = {
                "add-0001": {
                    "added_annotation_id": "add-0001",
                    "image_id": be3_rec["image_id"],
                    "label_path": reviewer.relative_path(be3_rec["label_path"]),
                    "source_path": reviewer.relative_path(be3_rec["source_image"]),
                    "source_filename": be3_rec["source_filename"],
                    "source_group": be3_rec["source_group"],
                    "image_sha256": be3_rec["image_sha256"],
                    "label_sha256": be3_rec["label_sha256"],
                    "source_sha256": be3_rec["source_sha256"],
                    "split": be3_rec["split"],
                    "class_id": 2,
                    "class_name": "oil_spot",
                    "coordinates": {"cx": 0.25, "cy": 0.25, "width": 0.15, "height": 0.15},
                    "decision": "add",
                    "resolution": "add",
                    "reviewer": "Human Reviewer",
                }
            }

            # Mark all duplicate pairs same_scene in train or test; verify exact-sha rejection first
            bad_dup_events = {}
            for case in cases:
                bad_dup_events[case["pair_id"]] = {
                    "pair_id": case["pair_id"],
                    "decision": "different_scenes",
                    "group_split": None,
                    "reviewer": "Human Reviewer",
                    "left": {
                        "image_id": case["left"]["image_id"],
                        "source_filename": case["left"]["source_filename"],
                        "source_path": reviewer.relative_path(case["left"]["source_image"]),
                        "source_group": case["left"]["source_group"],
                        "split": case["left"]["split"],
                        "sha256": case["left"]["source_sha256"],
                    },
                    "right": {
                        "image_id": case["right"]["image_id"],
                        "source_filename": case["right"]["source_filename"],
                        "source_path": reviewer.relative_path(case["right"]["source_image"]),
                        "source_group": case["right"]["source_group"],
                        "split": case["right"]["split"],
                        "sha256": case["right"]["source_sha256"],
                    },
                }
            _, bad_split_errors = exporter.resolve_split_assignments(records, cases, bad_dup_events)
            self.assertTrue(any("Exact SHA-256" in err for err in bad_split_errors))

            # Assign train/be1 & test/be2 -> train, and val/hole1 & test/hole2 -> val
            # Notice we also want test split non-empty: put val/hole1 & test/hole2 in test!
            good_dup_events = {}
            for case in cases:
                ids = {case["left"]["image_id"], case["right"]["image_id"]}
                dest = "test" if "test/hole2.png" in ids else "train"
                good_dup_events[case["pair_id"]] = {
                    **bad_dup_events[case["pair_id"]],
                    "decision": "same_scene",
                    "group_split": dest,
                }

            self.assertEqual(
                exporter.validate_annotation_events(annotations, annotation_events, class_names=class_names),
                [],
            )
            self.assertEqual(
                exporter.validate_added_annotation_events(records, added_events, class_names, class_names),
                [],
            )
            assignments, split_errors = exporter.resolve_split_assignments(records, cases, good_dup_events)
            self.assertEqual(split_errors, [])
            self.assertEqual(assignments["train/be1.png"], assignments["test/be2.png"])
            self.assertEqual(assignments["val/hole1.png"], assignments["test/hole2.png"])

            planned = exporter.build_export_plan(
                records,
                class_names,
                annotation_events,
                assignments,
                review_scope=class_names,
                added_events=added_events,
            )
            self.assertEqual(
                exporter.validate_export_plan(planned, class_names, duplicate_events=good_dup_events, dhash_threshold=4),
                [],
            )
            report = exporter.summarize(
                planned,
                class_names,
                annotation_events,
                good_dup_events,
                review_scope=class_names,
                added_events=added_events,
            )
            self.assertEqual(report["class_reassignments"], 1)
            self.assertEqual(report["added_annotations"], 1)
            self.assertEqual(set(report["reviewed_annotation_counts"]), set(class_names))

            oil1_plan = next(p for p in planned if p["image_id"] == "train/oil1.png")
            self.assertEqual(oil1_plan["output_boxes"][0]["class_name"], "hole")
            self.assertTrue(oil1_plan["output_lines"][0].startswith("1 "))

            be3_plan = next(p for p in planned if p["image_id"] == "train/be3.png")
            self.assertEqual(len(be3_plan["output_boxes"]), 2)
            self.assertEqual(be3_plan["output_boxes"][1]["class_name"], "oil_spot")

            # Write export files and verify train_localizer.validate_reviewed_export passes
            review_dir = root / "review_v002"
            review_dir.mkdir()
            with (review_dir / "annotation_decisions.jsonl").open("w", encoding="utf-8") as f:
                for ev in annotation_events.values():
                    f.write(json.dumps({**ev, "event_id": "e1", "revision": 1}) + "\n")
            with (review_dir / "added_annotations.jsonl").open("w", encoding="utf-8") as f:
                for ev in added_events.values():
                    f.write(json.dumps({**ev, "event_id": "e2", "revision": 1}) + "\n")
            with (review_dir / "duplicate_decisions.jsonl").open("w", encoding="utf-8") as f:
                for ev in good_dup_events.values():
                    f.write(json.dumps({**ev, "event_id": "e3", "revision": 1}) + "\n")
            (review_dir / "manifest.json").write_text(
                json.dumps({
                    "schema_version": 2,
                    "review_version": "v002",
                    "dataset_fingerprint": {"dataset_content_sha256": "abc"},
                    "class_names": class_names,
                    "review_scope": class_names,
                }),
                encoding="utf-8",
            )
            (review_dir / "source_inventory.csv").write_text("directory,image_count,status\n", encoding="utf-8")

            report.update({
                "schema_version": 2,
                "review_version": "v002",
                "export_version": "v002",
                "review_scope": class_names,
                "class_names": class_names,
                "annotation_reviewed": len(annotations),
                "duplicate_pairs_reviewed": len(cases),
            })
            export_dest = root / "localization-reviewed-v002"
            with patch.object(exporter, "version_directory", return_value=review_dir):
                exporter.perform_export(export_dest, "v002", planned, class_names, report)

            validated_report, _ = train_localizer.validate_reviewed_export(export_dest / "data.yaml")
            self.assertEqual(validated_report["added_annotations"], 1)
            self.assertEqual(validated_report["class_reassignments"], 1)

    def test_v001_backward_compatibility_in_train_validator(self):
        with tempfile.TemporaryDirectory() as tmp:
            export_dir = Path(tmp) / "localization-reviewed-v001"
            export_dir.mkdir()
            (export_dir / "data.yaml").write_text(
                yaml.safe_dump({
                    "path": ".",
                    "train": "images/train",
                    "val": "images/val",
                    "test": "images/test",
                    "nc": 3,
                    "names": ["broken_end", "hole", "oil_spot"],
                }),
                encoding="utf-8",
            )
            (export_dir / "dataset_report.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "review_version": "v001",
                    "export_version": "v001",
                    "class_names": ["broken_end", "hole", "oil_spot"],
                    "reviewed_annotation_counts": {"broken_end": 665, "hole": 689},
                    "annotation_reviewed": 1354,
                    "duplicate_pairs_reviewed": 3,
                    "image_count": 2,
                }),
                encoding="utf-8",
            )
            (export_dir / "review_manifest.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "review_version": "v001",
                    "class_names": ["broken_end", "hole", "oil_spot"],
                    "review_scope": ["broken_end", "hole"],
                    "dataset_fingerprint": {"dataset_content_sha256": "legacy"},
                }),
                encoding="utf-8",
            )
            (export_dir / "split_manifest.json").write_text(
                json.dumps({
                    "train/a.jpg": {"source_group": "g1", "output_split": "train"},
                    "val/b.jpg": {"source_group": "g2", "output_split": "val"},
                }),
                encoding="utf-8",
            )
            report, _ = train_localizer.validate_reviewed_export(export_dir / "data.yaml")
            self.assertEqual(report["review_version"], "v001")


class TrainLocalizerConfigTests(unittest.TestCase):
    def test_arg_parser_defaults_to_640_and_thin_defect_safe_augmentations(self):
        args = train_localizer.build_arg_parser().parse_args(
            ["--data", "datasets/localization-reviewed-v002/data.yaml"]
        )
        self.assertEqual(args.imgsz, 640)
        self.assertEqual(args.mosaic, 0.0)
        self.assertEqual(args.scale, 0.2)
        self.assertEqual(args.close_mosaic, 0)
        self.assertFalse(args.approve_reviewed_dataset)

    def test_validate_augmentation_params_enforces_bounds(self):
        self.assertEqual(
            train_localizer.validate_augmentation_params(0.0, 0.2, 0),
            (0.0, 0.2, 0),
        )
        for bad in ((-0.1, 0.2, 0), (1.1, 0.2, 0), (0.0, -0.01, 0), (0.0, 1.5, 0), (0.0, 0.2, -1)):
            with self.assertRaises(ValueError):
                train_localizer.validate_augmentation_params(*bad)

    def test_train_localizer_passes_imgsz_mosaic_scale_and_records_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_yaml = root / "data.yaml"
            data_yaml.write_text("names: [broken_end, hole, oil_spot]\n", encoding="utf-8")
            review_manifest = root / "review_manifest.json"
            review_manifest.write_text(
                json.dumps({"dataset_fingerprint": {"dataset_content_sha256": "abc"}}),
                encoding="utf-8",
            )
            best_pt = root / "best.pt"
            best_pt.write_bytes(b"pt")
            exported_onnx = root / "best.onnx"
            exported_onnx.write_bytes(b"onnx")

            def fake_train(**kwargs):
                Path(kwargs["project"], kwargs["name"]).mkdir(parents=True, exist_ok=True)

            mock_model = Mock()
            mock_model.train.side_effect = fake_train
            mock_model.trainer = types.SimpleNamespace(best=str(best_pt))
            mock_model.names = {0: "broken_end", 1: "hole", 2: "oil_spot"}
            mock_model.val.return_value = types.SimpleNamespace(
                box=types.SimpleNamespace(map50=0.4, map=0.25)
            )
            mock_model.export.return_value = str(exported_onnx)

            ultralytics_mod = types.ModuleType("ultralytics")
            ultralytics_mod.YOLO = Mock(return_value=mock_model)

            with patch.dict(sys.modules, {"ultralytics": ultralytics_mod}), patch.object(
                train_localizer,
                "validate_reviewed_export",
                return_value=(
                    {"export_version": "v002", "review_version": "v002"},
                    {"review_manifest": review_manifest},
                ),
            ), patch.object(
                train_localizer,
                "verify_dataset",
                return_value={
                    "train": {"images": 1, "boxes": 3, "empty_labels": 0, "class_counts": {0: 1, 1: 1, 2: 1}},
                    "val": {"images": 1, "boxes": 3, "empty_labels": 0, "class_counts": {0: 1, 1: 1, 2: 1}},
                },
            ), patch.object(
                train_localizer, "fingerprint_dataset", return_value="fp-sha"
            ):
                with patch.object(train_localizer, "Path", wraps=Path) as mock_path:
                    mock_path.side_effect = (
                        lambda *parts: (root / parts[0]) if parts == ("ml/checkpoints",) else Path(*parts)
                    )
                    # Call blocked first when unapproved
                    with self.assertRaises(PermissionError):
                        train_localizer.train_localizer(
                            data_yaml, 5, 640, 4, 0, 42, approve_reviewed_dataset=False
                        )

                    train_localizer.train_localizer(
                        data_yaml,
                        epochs=5,
                        img_size=640,
                        batch=4,
                        workers=0,
                        seed=42,
                        approve_reviewed_dataset=True,
                        mosaic=0.0,
                        scale=0.2,
                        close_mosaic=0,
                    )

            train_kwargs = mock_model.train.call_args.kwargs
            self.assertEqual(train_kwargs["imgsz"], 640)
            self.assertEqual(train_kwargs["mosaic"], 0.0)
            self.assertEqual(train_kwargs["scale"], 0.2)
            self.assertEqual(train_kwargs["close_mosaic"], 0)
            self.assertEqual(train_kwargs["epochs"], 5)
            self.assertEqual(train_kwargs["batch"], 4)
            self.assertEqual(train_kwargs["seed"], 42)

            manifests = list((root / "ml" / "checkpoints").rglob("candidate_training_manifest.json"))
            self.assertEqual(len(manifests), 1)
            recorded = json.loads(manifests[0].read_text(encoding="utf-8"))
            self.assertEqual(recorded["training"]["imgsz"], 640)
            self.assertEqual(recorded["training"]["mosaic"], 0.0)
            self.assertEqual(recorded["training"]["scale"], 0.2)
            self.assertEqual(recorded["training"]["close_mosaic"], 0)


if __name__ == "__main__":
    unittest.main()

