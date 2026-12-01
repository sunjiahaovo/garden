"""Resolve the inference contract without importing CUDA libraries."""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
from .runtime.scaling import SCALES

SOURCE_ROOT = Path(__file__).resolve().parents[1]
WEIGHT_NAMES = ("da3", "gv", "dp", "sam3", "sam3_bpe", "sam3d", "foundationpose")
MODEL_NAMES = ("da3", "sam3", "sam3d", "foundationpose", "dp")
FP_RUNS = ("2024-01-11-20-02-45", "2023-10-28-18-33-37")


def external_path(value, label):
    path = Path(value).expanduser().resolve()
    if path == SOURCE_ROOT or SOURCE_ROOT in path.parents:
        raise ValueError(f"{label} must be outside the source tree: {path}")
    for parent in (path, *path.parents):
        if (parent / ".git").exists():
            raise ValueError(f"{label} must be outside Git working trees: {path}")
    return path


def _keys(data, allowed, required, label):
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be an object")
    unknown, missing = set(data) - set(allowed), set(required) - set(data)
    if unknown or missing:
        raise ValueError(f"{label}: unknown keys={sorted(unknown)}, missing keys={sorted(missing)}")


def image_files(directory):
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"Image directory does not exist: {root}")
    def natural(path):
        return tuple((0, int(p)) if p.isdigit() else (1, p.lower()) for p in re.split(r"(\d+)", path.name))
    files = sorted((p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}), key=natural)
    if not files:
        raise ValueError(f"No RGB images found: {root}")
    return files


def load_objects(path, count):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Objects JSON must be a nonempty list")
    objects, ids = [], set()
    for i, obj in enumerate(raw):
        _keys(obj, {"object_id", "name", "selected_index", "bbox_xyxy"}, {"selected_index", "bbox_xyxy"}, f"object {i}")
        idx, ident = obj["selected_index"], obj.get("object_id", i)
        if type(idx) is not int or not 0 <= idx < count:
            raise ValueError(f"object {i}: selected_index is outside the image sequence")
        if type(ident) is not int or ident < 0 or ident in ids:
            raise ValueError(f"object {i}: object_id must be a unique nonnegative integer")
        bbox = obj["bbox_xyxy"]
        if not isinstance(bbox, list) or len(bbox) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in bbox):
            raise ValueError(f"object {i}: bbox_xyxy must contain four finite numbers")
        x1, y1, x2, y2 = bbox
        if not (0 <= x1 < x2 and 0 <= y1 < y2):
            raise ValueError(f"object {i}: invalid bbox_xyxy")
        name = obj.get("name", f"obj_{ident:03d}")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"object {i}: name must be a nonempty string")
        ids.add(ident)
        objects.append(dict(object_id=ident, name=name, selected_index=idx, bbox_xyxy=list(map(float, bbox))))
    return objects


@dataclass(frozen=True)
class Plan:
    images: list[str]
    objects: list[dict]
    output_dir: str
    cache_dir: str
    weights: dict[str, str]
    devices: dict[str, str]
    seed: int
    scale_strategy: str

    def to_dict(self):
        return asdict(self)


def resolve(config_file):
    config_file = Path(config_file).resolve()
    cfg = json.loads(config_file.read_text(encoding="utf-8"))
    allowed = {"images", "objects", "output_dir", "cache_dir", "weights", "devices", "seed", "scale_strategy"}
    _keys(cfg, allowed, allowed - {"seed", "scale_strategy"}, "config")
    def path(value):
        if not isinstance(value, str) or not value:
            raise ValueError("Paths must be nonempty strings")
        p = Path(value).expanduser()
        return (config_file.parent / p).resolve() if not p.is_absolute() else p.resolve()
    files = image_files(path(cfg["images"]))
    objects = load_objects(path(cfg["objects"]), len(files))
    output = external_path(path(cfg["output_dir"]), "output_dir")
    cache = external_path(path(cfg["cache_dir"]), "cache_dir")
    if output.exists():
        raise ValueError(f"output_dir already exists; choose a new run directory: {output}")
    if output == cache or output in cache.parents or cache in output.parents:
        raise ValueError("output_dir and cache_dir must not overlap")
    _keys(cfg["weights"], WEIGHT_NAMES, WEIGHT_NAMES, "weights")
    weights = {k: str(path(v)) for k, v in cfg["weights"].items()}
    for key, value in weights.items():
        p = Path(value)
        if key == "foundationpose":
            for run in FP_RUNS:
                for name in ("model_best.pth", "config.yml"):
                    if not (p / run / name).is_file():
                        raise ValueError(f"Missing FoundationPose asset: {p / run / name}")
        elif not p.is_file():
            raise ValueError(f"Missing {key} asset: {p}")
        if output == p or output in p.parents or cache == p or cache in p.parents:
            raise ValueError(f"Weights must not be inside output/cache directories: {p}")
    _keys(cfg["devices"], MODEL_NAMES, MODEL_NAMES, "devices")
    for key, device in cfg["devices"].items():
        if not isinstance(device, str) or re.fullmatch(r"cuda:\d+", device) is None:
            raise ValueError(f"devices.{key} must use an explicit CUDA ordinal, e.g. cuda:0")
    seed = cfg.get("seed", 42)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    strategy = cfg.get("scale_strategy", "mask_depth")
    if strategy not in SCALES:
        raise ValueError(f"Unknown scale_strategy: {strategy}")
    return Plan([str(p) for p in files], objects, str(output), str(cache), weights, cfg["devices"], seed, strategy)

