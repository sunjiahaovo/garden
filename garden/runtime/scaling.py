"""The two existing mesh scale choices and their post-DP policy."""
from dataclasses import dataclass
from typing import Callable


def sam3d_scale(outputs, mask, depth, intrinsics):
    import torch
    scale = outputs.get("scale")
    if scale is None or not torch.isfinite(torch.as_tensor(scale)).all() or not (torch.as_tensor(scale) > 0).all():
        raise ValueError("SAM3D did not produce a finite positive mesh scale")


def mask_depth_scale(outputs, mask, depth, intrinsics):
    import torch
    from .scale_from_mask_depth import estimate_mesh_scale_from_mask_depth
    mesh = outputs["mesh"][0]
    vertices = mesh.vertices if hasattr(mesh, "vertices") else mesh.verts_list()[0]
    value, metadata = estimate_mesh_scale_from_mask_depth(mask=mask, depth_map=depth, intrinsics=intrinsics, mesh_vertices=vertices.detach().cpu().numpy(), default_scale=1.0)
    if metadata.get("fallback", False) or not metadata.get("depth_diameter", 0) > 0 or not metadata.get("mesh_diameter", 0) > 0:
        raise ValueError(f"Mask-depth scale estimation failed: {metadata}")
    old = outputs.get("scale")
    scale = torch.tensor([[value] * 3], dtype=torch.float32)
    outputs["scale"] = scale.to(old) if torch.is_tensor(old) else scale
    outputs["scale_debug"] = metadata


@dataclass(frozen=True)
class ScaleSpec:
    apply: Callable
    optimize_after_dp: bool


SCALES = {"sam3d": ScaleSpec(sam3d_scale, True), "mask_depth": ScaleSpec(mask_depth_scale, True)}
