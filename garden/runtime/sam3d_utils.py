import os
from pathlib import Path

import numpy as np
import torch
import trimesh
from omegaconf import OmegaConf
from hydra.utils import instantiate

from sam3d_objects.inference import check_hydra_safety, WHITELIST_FILTERS, BLACKLIST_FILTERS

from .device_utils import _normalize_device, _cuda_index_from_device


def resolve_sam3d_config(config_file, device, compile=False):
    config_file = Path(config_file).resolve()
    config = OmegaConf.load(config_file)
    config.rendering_engine = "pytorch3d"
    config.compile_model = compile
    config.workspace_dir = str(config_file.parent)
    config.device = device
    # GARDEN always supplies the DA3 pointmap and intrinsics; MoGe is unused.
    config.depth_model = None
    required = ("ss_generator", "slat_generator", "ss_decoder", "slat_decoder_gs", "slat_decoder_mesh")
    for prefix in required:
        for suffix in ("_config_path", "_ckpt_path"):
            if not config.get(prefix + suffix):
                raise ValueError(f"SAM3D config missing {prefix + suffix}")
    for key, value in config.items():
        if key.endswith(("_config_path", "_ckpt_path")) and value is not None:
            path = (config_file.parent / value).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"SAM3D {key}: {path}")
            config[key] = str(path)
    check_hydra_safety(config, WHITELIST_FILTERS, BLACKLIST_FILTERS)
    return config


class Sam3dInferenceWrapper:
    def __init__(self, config_file: str, compile: bool = False, device: str = "cuda"):
        device = _normalize_device(device)
        self.device = device
        cuda_idx = _cuda_index_from_device(device)
        if cuda_idx is not None:
            torch.cuda.set_device(cuda_idx)
        config = resolve_sam3d_config(config_file, device, compile)
        if cuda_idx is not None:
            with torch.cuda.device(cuda_idx):
                self._pipeline = instantiate(config)
        else:
            self._pipeline = instantiate(config)

    def merge_mask_to_rgba(self, image, mask):
        mask = mask.astype(np.uint8) * 255
        mask = mask[..., None]
        rgba_image = np.concatenate([image[..., :3], mask], axis=-1)
        return rgba_image

    def __call__(self, image, mask, seed=None, pointmap=None, intrinsic=None) -> dict:
        if pointmap is None or intrinsic is None:
            raise ValueError("GARDEN SAM3D requires a DA3 pointmap and intrinsics")
        cuda_idx = _cuda_index_from_device(self.device)
        if cuda_idx is not None:
            torch.cuda.set_device(cuda_idx)
        if torch.is_tensor(pointmap):
            pointmap = pointmap.to(self._pipeline.device)
        if torch.is_tensor(intrinsic):
            intrinsic = intrinsic.to(self._pipeline.device)
        image = self.merge_mask_to_rgba(image, mask)
        return self._pipeline.run(
            image,
            None,
            seed,
            stage1_only=False,
            with_mesh_postprocess=False,
            with_texture_baking=False,
            with_layout_postprocess=True,
            use_vertex_color=True,
            stage1_inference_steps=None,
            pointmap=pointmap,
            intrinsic=intrinsic,
        )


def extract_trimesh_from_sam3d(sam3d_output: dict, apply_scale: bool = True) -> trimesh.Trimesh:
    mesh_list = sam3d_output.get("mesh")
    if mesh_list is None or len(mesh_list) == 0:
        raise ValueError("No mesh found in SAM3D output")

    mesh = mesh_list[0]
    vertices = mesh.vertices.detach().cpu().numpy()
    faces = mesh.faces.detach().cpu().numpy()

    vertex_colors = None
    if hasattr(mesh, "vertex_attrs") and mesh.vertex_attrs is not None:
        vertex_colors = mesh.vertex_attrs[:, :3].detach().cpu().numpy()

    if apply_scale:
        scale = sam3d_output.get("scale")
        if scale is not None:
            scale_np = scale.detach().cpu().numpy().reshape(1, 3)
            vertices = vertices * scale_np

    tri_mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_colors=vertex_colors,
    )
    return tri_mesh
