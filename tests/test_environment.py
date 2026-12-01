from types import SimpleNamespace
import unittest
from unittest.mock import patch
from garden.environment import check_runtime


class RuntimePreflightTests(unittest.TestCase):
    def test_missing_dependency_fails_before_native_import(self):
        with patch("garden.environment.importlib.util.find_spec", return_value=None), patch("garden.environment.importlib.import_module") as importer:
            with self.assertRaisesRegex(RuntimeError, "Missing runtime dependencies"):
                check_runtime(SimpleNamespace(devices={}))
            importer.assert_not_called()

    def test_torch_is_loaded_before_native_extensions(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 2))
        modules = {"torch": torch, "mycpp": SimpleNamespace(cluster_poses=lambda: None), "common": object()}
        with patch("garden.environment.importlib.util.find_spec", return_value=object()), patch(
            "garden.environment.importlib.import_module", side_effect=modules.__getitem__
        ) as importer:
            check_runtime(SimpleNamespace(devices={"dp": "cuda:1"}))
            self.assertEqual([call.args[0] for call in importer.call_args_list], ["torch", "mycpp", "common"])

    def test_source_namespace_is_not_a_compiled_extension(self):
        with patch("garden.environment.importlib.util.find_spec", return_value=object()), patch("garden.environment.importlib.import_module", return_value=SimpleNamespace()):
            with self.assertRaisesRegex(RuntimeError, "compiled extension"):
                check_runtime(SimpleNamespace(devices={}))


if __name__ == "__main__":
    unittest.main()
