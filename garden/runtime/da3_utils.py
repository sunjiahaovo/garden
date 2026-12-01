from typing import Optional, List
import numpy as np
import torch
from garden.models.da3.utils.geometry import depth_to_local_points, extrinsics_3x4_to_4x4

def _build_default_intrinsics(H: int, W: int):
    fov = 60
    f = W / (2 * np.tan(np.deg2rad(fov / 2)))
    intr = torch.tensor(
        [
            [f, 0, W / 2],
            [0, f, H / 2],
            [0, 0, 1],
        ]
    ).float()
    return intr

def run_da3_inference_multi(
    lit_module,
    images_np: List[np.ndarray],
    intrinsics: Optional[np.ndarray] = None,
    extrinsics: Optional[np.ndarray] = None,
):
    if images_np is None or len(images_np) == 0:
        raise ValueError("images_np is empty")

    H, W = images_np[0].shape[:2]
    device = next(lit_module.parameters()).device
    V = len(images_np)

    img_tensor = (
        torch.from_numpy(np.stack(images_np, axis=0))
        .float()
        .permute(0, 3, 1, 2)
        .unsqueeze(0)
        .to(device)
        / 255.0
    )  # (1, V, 3, H, W)

    if intrinsics is None:
        intr = _build_default_intrinsics(H, W).unsqueeze(0).unsqueeze(0).repeat(1, V, 1, 1).to(device)
    else:
        intr = torch.from_numpy(intrinsics).float().unsqueeze(0).to(device)

    batch = {"imgs": img_tensor}

    with torch.no_grad():
        _, _, preds = lit_module(batch, is_training=False)

    intrinsics_pred = preds.get("intrinsics", None) if isinstance(preds, dict) else None
    intrinsics_used = intrinsics_pred if intrinsics_pred is not None else intr

    depth = preds["depth"]  # (1, V, H, W)
    depth_conf = preds["depth_conf"]  # (1, V, H, W)
    points_local = depth_to_local_points(
        depth,
        intrinsics_used,
        H,
        W,
    )  # (1, V, H, W, 3)

    extrinsics = preds.get("extrinsics", None) if isinstance(preds, dict) else None
    R_c02gv = preds.get("R_c02gv", None) if isinstance(preds, dict) else None
    gs_world = None
    camera_poses = None
    points_world = None
    points_gv = None
    gv_camera_poses = None
    if extrinsics is not None:
        w2c_4x4 = extrinsics_3x4_to_4x4(extrinsics)  # (1, V, 4, 4)
        camera_poses = torch.linalg.inv(w2c_4x4)

        pts = points_local.squeeze(0)  # (V, H, W, 3)
        pts_flat = pts.reshape(V, -1, 3)
        ones = torch.ones((V, pts_flat.shape[1], 1), device=pts_flat.device, dtype=pts_flat.dtype)
        pts_h = torch.cat([pts_flat, ones], dim=-1)
        c2w = camera_poses.squeeze(0)  # (V, 4, 4)
        world_h = torch.bmm(pts_h, c2w.transpose(1, 2))
        points_world = world_h[..., :3].reshape(V, H, W, 3)
        if R_c02gv is not None:
            R = R_c02gv[0]
            points_gv = torch.einsum("ij, vhwj -> vhwi", R, points_world)
            # GV camera pose: gv_c2w = T_c02gv @ c2w
            # This matches how points are transformed: p_gv = R_c02gv @ p_world
            T_c02gv = torch.eye(4, device=c2w.device, dtype=c2w.dtype)
            T_c02gv[:3, :3] = R
            gv_camera_poses = torch.matmul(T_c02gv, c2w)

    if isinstance(preds, dict) and preds.get("gaussians", None) is not None:
        gs = preds["gaussians"]

        def _reshape_gs(t: torch.Tensor, *tail_shape: int):
            return t.reshape(1, V, H, W, *tail_shape)

        gs_world = {
            "means": _reshape_gs(gs.means, 3).squeeze(0),
            "scales": _reshape_gs(gs.scales, 3).squeeze(0),
            "rotations": _reshape_gs(gs.rotations, 4).squeeze(0),
            "harmonics": _reshape_gs(gs.harmonics, gs.harmonics.shape[-2], gs.harmonics.shape[-1]).squeeze(0),
            "opacities": _reshape_gs(gs.opacities, *gs.opacities.shape[2:]).squeeze(0),
        }

    return (
        points_local,
        depth,
        depth_conf,
        intrinsics_used,
        camera_poses,
        points_world,
        points_gv,
        gv_camera_poses,
        R_c02gv,
        gs_world,
    )
