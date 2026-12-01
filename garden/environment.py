"""Activate the bundled upstream namespaces at the runtime boundary."""
import importlib.util
import os
from pathlib import Path
import sys

from .config import SOURCE_ROOT, external_path


def activate(cache_dir):
    root = external_path(cache_dir, "cache_dir")
    root.mkdir(parents=True, exist_ok=True)
    locations = {"HF_HOME": "huggingface", "TORCH_HOME": "torch", "XDG_CACHE_HOME": "xdg", "TRITON_CACHE_DIR": "triton", "TORCH_EXTENSIONS_DIR": "extensions", "GRADIO_TEMP_DIR": "gradio", "TMPDIR": "tmp", "TEMP": "tmp", "TMP": "tmp", "MPLCONFIGDIR": "matplotlib", "NUMBA_CACHE_DIR": "numba", "CUDA_CACHE_PATH": "cuda"}
    for env, directory in locations.items():
        target = root / directory
        target.mkdir(exist_ok=True)
        os.environ[env] = str(target)
    import tempfile
    tempfile.tempdir = str(root / "tmp")
    os.environ["LIDRA_SKIP_INIT"] = "true"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    vendor = SOURCE_ROOT / "third_party"
    for path in (vendor, vendor / "FoundationPose"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    for name in ("sam3", "sam3d_objects"):
        if name in sys.modules:
            origin = Path(sys.modules[name].__file__).resolve()
            if vendor not in origin.parents:
                raise RuntimeError(f"An external {name} was already imported: {origin}; start a fresh Python process")


def check_runtime(plan):
    required = ("torch", "cv2", "trimesh", "scipy", "safetensors", "omegaconf", "hydra", "pytorch3d", "nvdiffrast", "depth_anything_3", "mujoco", "viser", "mycpp", "common", "gsplat", "utils3d")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError("Missing runtime dependencies: " + ", ".join(missing))
    # A source directory named mycpp can resolve as a namespace package even
    # when its compiled extension is absent. Check the callable boundary too.
    torch = importlib.import_module("torch")
    native = importlib.import_module("mycpp")
    if not callable(getattr(native, "cluster_poses", None)):
        raise RuntimeError("mycpp resolves to source files, not the compiled extension; check the build directory in PYTHONPATH")
    importlib.import_module("common")
    if not torch.cuda.is_available():
        raise RuntimeError("GARDEN inference requires a CUDA GPU")
    for name, device in plan.devices.items():
        if int(device.split(":")[1]) >= torch.cuda.device_count():
            raise RuntimeError(f"{name}: unavailable device {device}")

