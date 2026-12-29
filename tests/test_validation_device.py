"""Exercise val.py argument parsing and device dispatch without datasets or accelerators."""
import runpy
import sys
import types
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "val.py"


class ValidationDeviceTests(TestCase):
    def run_cli(self, task, device):
        calls = []

        class YOLO:
            def __init__(self, weights):
                self.weights = weights

            def val(self, **kwargs):
                calls.append((self.weights, kwargs))

        ultra = types.ModuleType("ultralytics")
        ultra.YOLO = YOLO
        validators = types.ModuleType("validators")
        for name in ("MxaDetectionValidator", "MxaPoseValidator", "MxaSegmentationValidator"):
            setattr(validators, name, type(name, (), {}))
        argv = [str(SCRIPT), "--weights", "fixture.pt", "--task", task,
                "--device", device, "--resolution", "768"]
        with patch.dict(sys.modules, {"ultralytics": ultra, "validators": validators}):
            with patch.object(sys, "argv", argv):
                runpy.run_path(str(SCRIPT), run_name="__main__")
        self.assertEqual(len(calls), 1)
        weights, kwargs = calls[0]
        self.assertEqual(weights, "fixture.pt")
        self.assertEqual(kwargs["imgsz"], 768)
        self.assertEqual(kwargs["data"], "coco-pose.yaml" if task == "pose" else "coco.yaml")
        return kwargs

    def test_explicit_cpu_and_cuda_are_forwarded(self):
        for task in ("detect", "seg", "pose"):
            for requested, expected in (("cpu", "cpu"), ("cuda", "0")):
                with self.subTest(task=task, device=requested):
                    self.assertEqual(self.run_cli(task, requested)["device"], expected)

    def test_mxa_preserves_its_validator_path(self):
        names = {"detect": "MxaDetectionValidator", "seg": "MxaSegmentationValidator",
                 "pose": "MxaPoseValidator"}
        for task, name in names.items():
            with self.subTest(task=task):
                kwargs = self.run_cli(task, "mxa")
                self.assertNotIn("device", kwargs)
                self.assertEqual(kwargs["validator"].__name__, name)
                self.assertEqual(kwargs["batch"], 1)
                self.assertEqual(kwargs["workers"], 0)
                self.assertFalse(kwargs["rect"])


if __name__ == "__main__":
    main()
