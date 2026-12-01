"""Explicit inference weight loading; no random or implicit-download fallback."""
import torch
from safetensors.torch import load_file
from . import gv_pickle


def load_da3(base_path, gv_path, device):
    from garden.models.da3.pipeline.da3_giant_pipeline_R_c02gv_w_gs import DA3GiantPipeline_R_c02gv_w_gs
    model = DA3GiantPipeline_R_c02gv_w_gs(freeze_backbone=True, predict_R_c02gv=True, predict_camera=True, dpt_depth_only=True, only_gv=False, predict_gs=True)
    base = {k.removeprefix("model."): v for k, v in load_file(base_path, device="cpu").items()}
    checkpoint = torch.load(gv_path, map_location="cpu", pickle_module=gv_pickle, weights_only=False)
    raw = checkpoint.get("state_dict", checkpoint)
    gv = {k.removeprefix("pipeline."): v for k, v in raw.items()}
    expected = model.state_dict()
    learned = {k for k in expected if k.startswith(("R_gv_decoder.", "R_gv_head."))}
    missing_gv = learned - gv.keys()
    if missing_gv:
        raise ValueError(f"GV checkpoint is incomplete: {sorted(missing_gv)[:12]}")
    merged = {k: v for k, v in base.items() if k in expected}
    merged.update({k: v for k, v in gv.items() if k in expected})
    # ImageNet normalization is a fixed code constant, not a learned weight.
    for key in ("image_mean", "image_std"):
        merged.setdefault(key, expected[key])
    model.load_state_dict(merged, strict=True)
    return model.eval().to(device)


def load_dp(ckpt_path, device):
    from garden.models.dp.pipeline.dp_pipeline import DPPipeline
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw = checkpoint.get("state_dict", checkpoint)
    state = {k.removeprefix("pipeline."): v for k, v in raw.items()}
    model = DPPipeline()
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)
