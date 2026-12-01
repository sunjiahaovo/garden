"""Execute the real orchestrator with model boundaries replaced by test doubles.

These tests exercise orchestration only, not neural inference or GPU behavior.
"""
import json
from pathlib import Path
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch
import numpy as np

from garden.config import Plan
from garden.pipeline import infer


class Tensor(np.ndarray):
    def detach(self): return self
    def cpu(self): return self


class PipelineTests(unittest.TestCase):
    def execute(self, root, failure=None):
        image = root / "input.png"
        image.write_bytes(b"input identity fixture")
        weights = {}
        for name in ("da3", "gv", "dp", "sam3", "sam3_bpe", "sam3d", "foundationpose"):
            path = root / name
            path.write_bytes(b"weight identity fixture")
            weights[name] = str(path)
        objects = [dict(object_id=i, name=f"object {i}", selected_index=0, bbox_xyxy=[0, 0, 1, 1]) for i in (2, 7)]
        plan = Plan([str(image)], objects, str(root / "run"), str(root / "cache"), weights, {k: "cuda:0" for k in ("da3", "sam3", "sam3d", "foundationpose", "dp")}, 42, "mask_depth")
        store, calls = {}, []
        def save(data, path):
            Path(path).write_bytes(b"serialized fixture")
            store[str(path)] = data
        torch = ModuleType("torch")
        torch.is_tensor = lambda x: isinstance(x, Tensor)
        torch.isfinite = np.isfinite
        torch.from_numpy = lambda x: x.view(Tensor)
        torch.manual_seed = Mock()
        torch.cuda = Mock()
        torch.save = save
        torch.load = lambda path, **kwargs: store[str(path)]
        def reconstruct(*args):
            calls.append("reconstruction")
            value = np.ones((1,), dtype=np.float32).view(Tensor)
            return (*([value] * 9), {"means": value})
        def object_stage(obj, *args):
            self.assertEqual(args[-1], "mask_depth")
            calls.append(obj["object_id"])
            if obj["object_id"] == failure:
                raise RuntimeError("fixture model failure")
            return dict(obj)
        def scene_stage(out, *args, **kwargs):
            calls.append("disentanglement")
            self.assertTrue(kwargs["enable_scale_optimization"])
            mesh = dict(vertices=np.ones((3, 3)), faces=np.array([[0, 1, 2]]))
            path = Path(out) / "scene_data_auto.pt"
            save(dict(point_cloud={"points": np.ones((1, 3))}, object_meshes=[mesh, mesh], floor_meshes=[mesh]), path)
            return str(path)
        def export(scene, out, **kwargs):
            calls.append("export")
            out.mkdir()
            xml = out / "scene.xml"
            xml.write_text("fixture xml")
            return xml, [], []
        def module(name, **functions):
            m = ModuleType(name)
            m.__dict__.update(functions)
            return m
        replacements = {
            "torch": torch,
            "garden.runtime.io_utils": module("io", load_images=lambda _: [np.zeros((2, 2, 3), dtype=np.uint8)], validate_image_boxes=lambda *a: None),
            "garden.runtime.weights": module("weights", load_da3=lambda *a: object()),
            "garden.runtime.da3_utils": module("da3", run_da3_inference_multi=reconstruct),
            "garden.runtime.sam3_utils": module("sam3", setup_sam3=lambda *a: object()),
            "garden.runtime.sam3d_utils": module("sam3d", resolve_sam3d_config=lambda *a: None, Sam3dInferenceWrapper=lambda *a, **kw: object()),
            "garden.runtime.objects": module("objects", reconstruct_object=object_stage),
            "garden.runtime.scene": module("scene", _run_foundation_pose_for_objects=lambda *a: calls.append("poses"), _auto_delete_and_save=scene_stage),
            "garden.simulation": module("sim", prepare_simulation_files=export),
        }
        with patch.dict("sys.modules", replacements), patch("garden.pipeline.activate"), patch("garden.pipeline.check_runtime"):
            if failure is None:
                infer(plan)
            else:
                with self.assertRaisesRegex(RuntimeError, "fixture model failure"):
                    infer(plan)
        return calls, json.loads((root / "run/manifest.json").read_text())

    def test_success_has_all_objects_and_ordered_stages(self):
        with tempfile.TemporaryDirectory(prefix="garden-pipeline-") as temp:
            calls, manifest = self.execute(Path(temp))
            self.assertEqual(calls, ["reconstruction", 2, 7, "poses", "disentanglement", "export"])
            self.assertEqual(manifest["status"], "COMPLETE")
            self.assertEqual(manifest["stages"]["objects"]["completed_object_ids"], [2, 7])
            self.assertTrue(all(s["status"] == "COMPLETE" for s in manifest["stages"].values()))

    def test_object_failure_preserves_upstream_and_stops_downstream(self):
        with tempfile.TemporaryDirectory(prefix="garden-pipeline-") as temp:
            root = Path(temp)
            calls, manifest = self.execute(root, failure=7)
            self.assertEqual(calls, ["reconstruction", 2, 7])
            self.assertTrue((root / "run/reconstruction.pt").is_file())
            self.assertEqual(manifest["status"], "INCOMPLETE")
            self.assertEqual(manifest["stages"]["objects"]["completed_object_ids"], [2])
            self.assertEqual(manifest["stages"]["objects"]["current_object_id"], 7)
            self.assertEqual(manifest["stages"]["poses"]["status"], "NOT_STARTED")


if __name__ == "__main__":
    unittest.main()
