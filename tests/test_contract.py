"""CPU-only tests for public entry, input validation and terminal run state."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from garden.__main__ import main
from garden.config import SOURCE_ROOT, WEIGHT_NAMES, MODEL_NAMES, FP_RUNS, resolve, external_path
from garden.defaults import STAGES
from garden.manifest import Run


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="garden-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        images = self.root / "images"
        images.mkdir()
        # These are path fixtures, not images used for model inference.
        for name in ("view10.png", "view2.png", "view1.png"):
            (images / name).write_bytes(b"path fixture")
        weights = {}
        for name in WEIGHT_NAMES:
            path = self.root / "inputs/checkpoints" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name == "foundationpose":
                for run in FP_RUNS:
                    for file in ("config.yml", "model_best.pth"):
                        asset = path / run / file
                        asset.parent.mkdir(parents=True, exist_ok=True)
                        asset.write_bytes(b"asset fixture")
            else:
                path.write_bytes(b"asset fixture")
            weights[name] = str(path.relative_to(self.root))
        self.objects = [dict(object_id=3, name="chair", selected_index=1, bbox_xyxy=[1, 2, 20, 30])]
        self.cfg = dict(images="images", objects="objects.json", output_dir="run", cache_dir="cache", weights=weights, devices={k: "cuda:0" for k in MODEL_NAMES})
        self.config_file = self.root / "config.json"
        self.write()

    def write(self):
        self.config_file.write_text(json.dumps(self.cfg), encoding="utf-8")
        (self.root / "objects.json").write_text(json.dumps(self.objects), encoding="utf-8")

    def test_public_preflight_natural_order_relative_assets_no_output(self):
        out = io.StringIO()
        with redirect_stdout(out):
            main(["preflight", "--config", str(self.config_file)])
        report = json.loads(out.getvalue())
        self.assertEqual([Path(p).name for p in report["plan"]["images"]], ["view1.png", "view2.png", "view10.png"])
        self.assertEqual(report["plan"]["scale_strategy"], "mask_depth")
        self.assertEqual(report["level"], "paths-and-schema")
        self.assertFalse((self.root / "run").exists())
        self.assertFalse((self.root / "cache").exists())

    def test_missing_weight_and_adjacent_valid_asset(self):
        path = self.root / self.cfg["weights"]["gv"]
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Missing gv"):
            resolve(self.config_file)
        path.write_bytes(b"asset fixture")
        self.assertEqual(resolve(self.config_file).weights["gv"], str(path))

    def test_unknown_config_and_strategy_rejected(self):
        self.cfg["invented"] = True
        self.write()
        with self.assertRaisesRegex(ValueError, "unknown keys"):
            resolve(self.config_file)
        del self.cfg["invented"]
        self.cfg["scale_strategy"] = "unknown"
        self.write()
        with self.assertRaisesRegex(ValueError, "Unknown scale_strategy"):
            resolve(self.config_file)

    def test_duplicate_objects_nonfinite_bbox_invalid_view(self):
        for field, value in (("bbox_xyxy", [1, 2, float("nan"), 30]), ("selected_index", 3), ("selected_index", 1.0)):
            with self.subTest(field=field, value=value):
                original = self.objects[0][field]
                self.objects[0][field] = value
                self.write()
                with self.assertRaises(ValueError):
                    resolve(self.config_file)
                self.objects[0][field] = original
        self.objects.append(dict(self.objects[0]))
        self.write()
        with self.assertRaisesRegex(ValueError, "unique"):
            resolve(self.config_file)

    def test_reject_source_output_and_other_git_tree(self):
        with self.assertRaisesRegex(ValueError, "source tree"):
            external_path(SOURCE_ROOT / "outputs/test", "output")
        other = self.root / "other-repo"
        (other / ".git").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "Git working trees"):
            external_path(other / "outputs", "output")
        self.assertEqual(external_path(self.root / "outside", "output"), self.root / "outside")

    def test_existing_run_and_cache_overlap_rejected(self):
        (self.root / "run").mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            resolve(self.config_file)
        (self.root / "run").rmdir()
        self.cfg["cache_dir"] = "run/cache"
        self.write()
        with self.assertRaisesRegex(ValueError, "overlap"):
            resolve(self.config_file)

    def test_failure_is_persisted_without_false_success(self):
        run = Run(resolve(self.config_file))
        with self.assertRaisesRegex(RuntimeError, "model failed"):
            with run.stage("images"):
                raise RuntimeError("model failed")
        data = json.loads((run.root / "manifest.json").read_text())
        self.assertEqual(data["status"], "INCOMPLETE")
        self.assertEqual(data["stages"]["images"]["status"], "ERROR")
        self.assertEqual(data["stages"]["objects"]["status"], "NOT_STARTED")
        with self.assertRaises(RuntimeError):
            run.finish({})

    def test_stage_order_completion_and_no_overwrite(self):
        plan = resolve(self.config_file)
        run = Run(plan)
        with self.assertRaisesRegex(ValueError, "stage order"):
            with run.stage("objects"):
                pass
        for stage in STAGES:
            with run.stage(stage):
                pass
        artifact = run.root / "result.txt"
        artifact.write_text("fixture output")
        run.finish({"fixture": artifact})
        self.assertEqual(json.loads((run.root / "manifest.json").read_text())["status"], "COMPLETE")
        with self.assertRaises(FileExistsError):
            Run(plan)


if __name__ == "__main__":
    unittest.main()
