import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
import review_localization_dataset as reviewer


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
    def make_app(self):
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
                "v999",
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
    def annotation_item():
        box = {
            "class_id": 1,
            "class_name": "hole",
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
            "source_group": "fa::Hole::sample-source.jpg",
            "image_sha256": "image-hash",
            "label_sha256": "label-hash",
            "source_sha256": "source-hash",
            "split": "train",
            "boxes": [box],
        }
        return {
            "annotation_id": "annotation-1",
            "record": record,
            "box": box,
        }

    @staticmethod
    def duplicate_case():
        def image(image_id, filename):
            return {
                "image_id": image_id,
                "source_filename": filename,
                "source_image": Path(filename),
                "source_group": f"fa::Hole::{filename}",
                "source_sha256": f"{filename}-hash",
                "split": "train",
            }

        return {
            "pair_id": "pair-1",
            "left": image("train/left.jpg", "left.jpg"),
            "right": image("test/right.jpg", "right.jpg"),
        }

    def test_controls_tabs_and_responsive_image_fit(self):
        app, root = self.make_app()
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
                "Incorrect: Remove Annotation",
                "Uncertain",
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

    def test_annotation_decisions_save_immediately(self):
        actions = (
            ("Correct", "correct", "keep"),
            ("Incorrect: Use Replacement Box", "incorrect", "replace"),
            ("Incorrect: Remove Annotation", "incorrect", "remove"),
            ("Uncertain", "uncertain", "undecided"),
        )
        for text, decision, resolution in actions:
            with self.subTest(button=text):
                app, _root = self.make_app()
                item = self.annotation_item()
                app.annotations = [item]
                app.annotation_index = 0
                app.annotation_events = {}
                app.pending_box = (
                    {"cx": 0.45, "cy": 0.55, "width": 0.1, "height": 0.12}
                    if resolution == "replace"
                    else None
                )
                app.pending_boxes = {}
                app.render_annotation = Mock()
                saved = {
                    "annotation_id": item["annotation_id"],
                    "revision": 1,
                    "decision": decision,
                }
                with patch.object(reviewer, "append_event", return_value=saved) as append:
                    self.button(app, text).options["command"]()

                event = append.call_args.args[2]
                self.assertEqual(event["decision"], decision)
                self.assertEqual(event["resolution"], resolution)
                self.assertEqual(event["original_coordinates"]["width"], 0.2)
                self.assertEqual(append.call_count, 1)
                self.assertEqual(app.annotation_feedback.text, "Saved revision 1.")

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

    def test_duplicate_decisions_save_immediately(self):
        decisions = (
            ("Same Scene", "same_scene"),
            ("Different Scenes", "different_scenes"),
            ("Uncertain", "uncertain"),
        )
        for text, decision in decisions:
            with self.subTest(button=text):
                app, _root = self.make_app()
                app.cases = [self.duplicate_case()]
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


if __name__ == "__main__":
    unittest.main()
