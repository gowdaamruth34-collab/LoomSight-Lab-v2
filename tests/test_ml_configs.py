import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ML_DIR = str(Path(__file__).resolve().parents[1] / "ml")
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)


def _import_with_stubs(module_name: str, missing_names: tuple[str, ...]):
    stubs = {}
    for name in missing_names:
        if name not in sys.modules:
            mod = types.ModuleType(name)
            if name == "numpy":
                mod.float32 = float
                mod.array = lambda v, dtype=None: list(v)
                mod.ndarray = object
            elif name == "PIL":
                mod.Image = types.SimpleNamespace(
                    Resampling=types.SimpleNamespace(BILINEAR=2),
                    open=Mock(),
                )
            elif name == "PIL.Image":
                mod.Resampling = types.SimpleNamespace(BILINEAR=2)
                mod.open = Mock()
            elif name == "onnxruntime":
                mod.InferenceSession = Mock()
            elif name == "yaml":
                mod.safe_load = Mock(return_value={})
            stubs[name] = mod
    with patch.dict(sys.modules, stubs):
        if module_name in sys.modules:
            del sys.modules[module_name]
        return __import__(module_name)


train_localizer = _import_with_stubs("train_localizer", ("yaml",))
test_material_onnx = _import_with_stubs(
    "test_material_onnx", ("numpy", "onnxruntime", "PIL", "PIL.Image")
)


class StdlibTrainLocalizerTests(unittest.TestCase):
    def test_defaults_and_validation(self):
        args = train_localizer.build_arg_parser().parse_args(
            ["--data", "datasets/localization-reviewed-v002/data.yaml"]
        )
        self.assertEqual(args.imgsz, 640)
        self.assertEqual(args.mosaic, 0.0)
        self.assertEqual(args.scale, 0.2)
        self.assertEqual(args.close_mosaic, 0)
        self.assertFalse(args.approve_reviewed_dataset)

        self.assertEqual(
            train_localizer.validate_augmentation_params(0.0, 0.2, 0),
            (0.0, 0.2, 0),
        )
        for bad in ((-0.1, 0.2, 0), (1.1, 0.2, 0), (0.0, -0.01, 0), (0.0, 1.5, 0), (0.0, 0.2, -1)):
            with self.assertRaises(ValueError):
                train_localizer.validate_augmentation_params(*bad)

    def test_train_localizer_forwards_params_and_requires_approval(self):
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
                with self.assertRaises(PermissionError):
                    train_localizer.train_localizer(
                        data_yaml, 5, 640, 4, 0, 42, approve_reviewed_dataset=False
                    )

                with patch.object(train_localizer, "Path", wraps=Path) as mock_path:
                    mock_path.side_effect = (
                        lambda *parts: (root / parts[0]) if parts == ("ml/checkpoints",) else Path(*parts)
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


class StdlibMaterialOodGateTests(unittest.TestCase):
    def test_six_material_ood_gate_behavior(self):
        classes = ["Cotton", "Cotton MIxed", "Polyester"]

        cotton = test_material_onnx.evaluate_material_prediction(
            classes, [4.2, 0.1, 0.2], confidence_threshold=0.65, max_free_energy=0.5
        )
        self.assertEqual(cotton["prediction"], "Cotton")
        self.assertIsNone(cotton["rejectionReason"])

        polyester = test_material_onnx.evaluate_material_prediction(
            classes, [0.1, 0.2, 4.2], confidence_threshold=0.65, max_free_energy=0.5
        )
        self.assertEqual(polyester["prediction"], "Polyester")
        self.assertIsNone(polyester["rejectionReason"])

        cotton_mixed = test_material_onnx.evaluate_material_prediction(
            classes, [0.1, 4.2, 0.2], confidence_threshold=0.65
        )
        self.assertEqual(cotton_mixed["prediction"], "Unknown")
        self.assertEqual(cotton_mixed["rejectionReason"], "unsupported_category")

        ood_high_entropy = test_material_onnx.evaluate_material_prediction(
            classes, [0.66, 0.17, 0.17], confidence_threshold=0.65
        )
        self.assertEqual(ood_high_entropy["prediction"], "Unknown")
        self.assertEqual(ood_high_entropy["rejectionReason"], "high_prediction_entropy")

        ood_low_logit_margin = test_material_onnx.evaluate_material_prediction(
            classes,
            [2.0, 1.2, -3.0],
            confidence_threshold=0.65,
            temperature=0.5,
        )
        self.assertEqual(ood_low_logit_margin["prediction"], "Unknown")
        self.assertEqual(ood_low_logit_margin["rejectionReason"], "insufficient_logit_margin")

        ood_high_energy = test_material_onnx.evaluate_material_prediction(
            classes, [-1.0, -3.5, -4.0], confidence_threshold=0.65, max_free_energy=0.5
        )
        self.assertEqual(ood_high_energy["prediction"], "Unknown")
        self.assertEqual(ood_high_energy["rejectionReason"], "high_ood_energy")


if __name__ == "__main__":
    unittest.main()
