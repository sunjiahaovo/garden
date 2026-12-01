"""
DP (Delete Point) utility functions for point cloud binary classification.

This module provides functions for:
- Loading DP model from checkpoint
- Data preprocessing (voxel downsampling, normalization, bbox cropping)
- DP model inference
- Label restoration from downsampled to original points
"""

import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import trimesh
from trimesh.sample import sample_surface
from scipy.spatial import cKDTree

from garden.runtime.vis_helpers import (
    _flatten_points_colors,
    _compute_default_conf_thresh,
)


# -------------------------------------------------------------------------
# DP Model Loading
# -------------------------------------------------------------------------




# -------------------------------------------------------------------------
# Data Processing (GV BBox + Pair Preprocess)
# -------------------------------------------------------------------------


def extract_mesh_from_sam3d(sam3d_output: dict, apply_scale: bool = True) -> trimesh.Trimesh:
    """Extract trimesh from SAM3D output."""
    mesh_list = sam3d_output.get("mesh")
    if mesh_list is None or len(mesh_list) == 0:
        raise ValueError("No mesh found in SAM3D output")

    raw_mesh = mesh_list[0]

    # Get vertices and faces
    if hasattr(raw_mesh, "vertices"):
        vertices = raw_mesh.vertices.detach().cpu().numpy()
    else:
        vertices = raw_mesh.verts_list()[0].detach().cpu().numpy()

    if hasattr(raw_mesh, "faces"):
        faces = raw_mesh.faces.detach().cpu().numpy()
    else:
        faces = raw_mesh.faces_list()[0].detach().cpu().numpy()

    # Apply scale
    if apply_scale:
        scale = sam3d_output.get("scale")
        if scale is not None:
            scale_np = scale.detach().cpu().numpy().reshape(1, 3)
            vertices = vertices * scale_np

    # P3D to CV coordinate conversion (rotate 180° around Z axis)
    R_p3d_to_cv = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float32)
    vertices = vertices @ R_p3d_to_cv.T

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    # Add colors if available
    if hasattr(raw_mesh, "vertex_attrs") and raw_mesh.vertex_attrs is not None:
        colors = raw_mesh.vertex_attrs.detach().cpu().numpy()[:, :3]
        mesh.visual.vertex_colors = colors

    return mesh


def get_mesh_vertices_in_gv(
    mesh: trimesh.Trimesh,
    local_pose: Optional[np.ndarray],
    camera_poses: np.ndarray,
    R_c02gv: np.ndarray,
    query_view_idx: int,
    use_gv_info: bool = False,
) -> np.ndarray:
    """Transform mesh vertices to GV coordinate system.
    
    Args:
        use_gv_info: If True, use gravity-aligned transformation (only yaw + translation).
                     SAM3D mesh has gravity along -Z, GV has gravity along +Y.
    """
    # Gravity alignment: rotate mesh -Z to GV +Y (rotate around X by +90 deg)
    R_gravity_align = np.array(
        [[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64
    )

    if local_pose is not None and camera_poses is not None and R_c02gv is not None:
        cam2world = camera_poses
        if cam2world.ndim == 4:
            cam2world = cam2world[0]

        if use_gv_info:
            # USE GV INFORMATION FLOW
            fix_p3d_cv = np.array(
                [[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                dtype=np.float64,
            )
            fix_p3d_cv_rot = fix_p3d_cv[:3, :3]
            
            pose_cam_full = local_pose @ fix_p3d_cv
            world_pose_full = cam2world[query_view_idx] @ pose_cam_full
            R_world = world_pose_full[:3, :3]
            t_world = world_pose_full[:3, 3]
            R_gv_mat = R_c02gv.astype(np.float64)
            R_full = R_gv_mat @ R_world
            t_full_gv = R_gv_mat @ t_world
            
            yaw = np.arctan2(-R_full[2, 0], R_full[0, 0])
            cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
            R_yaw = np.array(
                [[cos_yaw, 0, sin_yaw], [0, 1, 0], [-sin_yaw, 0, cos_yaw]],
                dtype=np.float64,
            )
            
            R_gravity_align_cv = R_gravity_align @ fix_p3d_cv_rot
            verts_aligned = R_gravity_align_cv @ mesh.vertices.T
            verts_rotated = R_yaw @ verts_aligned
            verts_gv = verts_rotated + t_full_gv.reshape(3, 1)
            return verts_gv.T.astype(np.float32)

        # Original flow: full pose transformation
        verts_h = np.hstack([mesh.vertices, np.ones((len(mesh.vertices), 1))])
        world_pose = cam2world[query_view_idx] @ local_pose
        verts_world = (world_pose @ verts_h.T).T[:, :3]
        R_gv = R_c02gv.astype(np.float64)
        verts_gv = (R_gv @ verts_world.T).T
        return verts_gv.astype(np.float32)

    # Fallback
    verts_h = np.hstack([mesh.vertices, np.ones((len(mesh.vertices), 1))])
    if local_pose is not None and camera_poses is not None:
        cam2world = camera_poses[0] if camera_poses.ndim == 4 else camera_poses
        world_pose = cam2world[query_view_idx] @ local_pose
        verts_world = (world_pose @ verts_h.T).T[:, :3]
        if R_c02gv is not None:
            R_gv = R_c02gv.astype(np.float64)
            return (R_gv @ verts_world.T).T.astype(np.float32)
        return verts_world.astype(np.float32)
    else:
        if R_c02gv is not None:
            R_gv = R_c02gv.astype(np.float64)
            return (R_gv @ mesh.vertices.T).T.astype(np.float32)
        return mesh.vertices.astype(np.float32)


def voxel_downsample_indices(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Voxel downsampling, return indices of kept points."""
    if voxel_size is None or voxel_size <= 0:
        return np.arange(points.shape[0])
    coords = np.floor(points / float(voxel_size)).astype(np.int64)
    coords_view = coords.view([("", coords.dtype)] * 3)
    _, unique_idx = np.unique(coords_view, return_index=True)
    return unique_idx


def normalize_points(
    points: np.ndarray, cond_points: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize points and condition points jointly."""
    all_points = np.concatenate([points, cond_points], axis=0)
    center = all_points.mean(axis=0)
    std = all_points.std(axis=0)
    points_norm = (points - center) / (std + 1e-8)
    cond_norm = (cond_points - center) / (std + 1e-8)
    return (
        points_norm.astype(np.float32),
        cond_norm.astype(np.float32),
        center.astype(np.float32),
        std.astype(np.float32),
    )


def restore_labels_to_original(
    original_points: np.ndarray,
    downsampled_points: np.ndarray,
    downsampled_labels: np.ndarray,
    downsampled_probs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """使用 KDTree 近邻匹配将 label 还原到原始点云."""
    tree = cKDTree(downsampled_points)
    _, indices = tree.query(original_points, k=1)
    restored_labels = downsampled_labels[indices]
    restored_probs = downsampled_probs[indices] if downsampled_probs is not None else None
    return restored_labels, restored_probs


def apply_gv_bbox_crop(
    points_gv: np.ndarray,
    colors: np.ndarray,
    mesh_verts_gv: np.ndarray,
    bbox_scale: float = 1.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crop GV points to mesh bounding box region."""
    bbox_min = mesh_verts_gv.min(axis=0)
    bbox_max = mesh_verts_gv.max(axis=0)
    bbox_center = (bbox_min + bbox_max) * 0.5
    bbox_half = (bbox_max - bbox_min) * 0.5 * bbox_scale
    bbox_min = bbox_center - bbox_half
    bbox_max = bbox_center + bbox_half

    in_bbox = (
        (points_gv[:, 0] >= bbox_min[0])
        & (points_gv[:, 0] <= bbox_max[0])
        & (points_gv[:, 1] >= bbox_min[1])
        & (points_gv[:, 1] <= bbox_max[1])
        & (points_gv[:, 2] >= bbox_min[2])
        & (points_gv[:, 2] <= bbox_max[2])
    )

    return points_gv[in_bbox], colors[in_bbox], in_bbox


def prepare_dp_input(
    pipeline_results: dict,
    sam3d_output: dict,
    local_pose: Optional[np.ndarray],
    bbox_scale: float = 1.5,
    voxel_size: float = 0.1,
    condition_points_num: int = 4096,
    conf_thresh: Optional[float] = None,
    query_view_idx_override: Optional[int] = None,
    use_gv_info: bool = False,
) -> Dict[str, np.ndarray]:
    """Prepare DP model input from pipeline results.
    
    Args:
        conf_thresh: If provided, use this threshold. Otherwise compute default.
    """
    # Extract data from pipeline results
    if "da3_points_gv" in pipeline_results:
        da3_points_gv = pipeline_results["da3_points_gv"].numpy()
        if da3_points_gv.ndim == 5:
            da3_points_gv = da3_points_gv[0]
    else:
        raise ValueError("da3_points_gv not found in pipeline results")

    images_rgb = pipeline_results["images"].numpy()
    if images_rgb.ndim == 5:
        images_rgb = images_rgb[0]

    camera_poses = None
    if pipeline_results.get("da3_camera_poses") is not None:
        camera_poses = pipeline_results["da3_camera_poses"].numpy()

    R_c02gv = None
    if pipeline_results.get("da3_R_c02gv") is not None:
        R_c02gv = pipeline_results["da3_R_c02gv"].numpy()
        if R_c02gv.ndim == 3:
            R_c02gv = R_c02gv[0]

    query_view_idx = int(pipeline_results.get("sam3d_query_view_idx", 0))
    if query_view_idx_override is not None:
        query_view_idx = int(query_view_idx_override)

    da3_depth_confs = None
    if pipeline_results.get("da3_depth_confs") is not None:
        da3_depth_confs = pipeline_results["da3_depth_confs"].numpy()
        if da3_depth_confs.ndim == 4:
            da3_depth_confs = da3_depth_confs[0]

    # Extract mesh
    mesh = extract_mesh_from_sam3d(sam3d_output, apply_scale=True)

    # Get mesh vertices in GV space
    mesh_verts_gv = get_mesh_vertices_in_gv(
        mesh, local_pose, camera_poses, R_c02gv, query_view_idx, use_gv_info=use_gv_info
    )

    # Flatten GV points and colors
    # Use provided conf_thresh or compute default
    if conf_thresh is None:
        conf_thresh = _compute_default_conf_thresh(da3_depth_confs) if da3_depth_confs is not None else None
    points_gv, colors = _flatten_points_colors(
        da3_points_gv,
        images_rgb,
        view_mask=None,
        center=None,
        filter_z=False,
        confs_vhw=da3_depth_confs,
        conf_thresh=conf_thresh,
    )
    # Apply GV BBox cropping
    points_cropped, colors_cropped, in_bbox_mask = apply_gv_bbox_crop(
        points_gv, colors, mesh_verts_gv, bbox_scale=bbox_scale
    )

    if points_cropped.shape[0] == 0:
        raise ValueError("No points left after GV BBox cropping")

    print(f"GV BBox cropping: {points_gv.shape[0]} -> {points_cropped.shape[0]} points")

    # Sample condition points from mesh
    cond_points = sample_surface(mesh, condition_points_num)[0].astype(np.float32)

    # Transform condition points to GV space
    if R_c02gv is not None:
        if local_pose is not None and camera_poses is not None:
            cam2world = camera_poses[0] if camera_poses.ndim == 4 else camera_poses
            world_pose = cam2world[query_view_idx] @ local_pose
            cond_h = np.hstack([cond_points, np.ones((len(cond_points), 1))])
            cond_world = (world_pose @ cond_h.T).T[:, :3]
            cond_points_gv = (R_c02gv @ cond_world.T).T.astype(np.float32)
        else:
            cond_points_gv = (R_c02gv @ cond_points.T).T.astype(np.float32)
    else:
        cond_points_gv = cond_points

    # Normalize
    points_norm, cond_norm, center, std = normalize_points(points_cropped, cond_points_gv)

    # Save pre-downsample data for label restoration
    points_before_downsample = points_norm.copy()
    colors_before_downsample = colors_cropped.copy()

    # Voxel downsample scene points
    keep_idx = voxel_downsample_indices(points_norm, voxel_size)
    points_downsampled = points_norm[keep_idx]
    colors_downsampled = colors_cropped[keep_idx]

    print(f"After voxel downsample: {len(keep_idx)} points (original: {len(points_before_downsample)})")

    # Update mesh vertices for visualization (normalized)
    mesh_verts_norm = (mesh_verts_gv - center) / (std + 1e-8)

    return {
        "points": points_downsampled,
        "condition_points": cond_norm,
        "colors": colors_downsampled,
        "center": center,
        "std": std,
        "mesh": mesh,
        "mesh_verts_gv": mesh_verts_gv,
        "mesh_verts_norm": mesh_verts_norm.astype(np.float32),
        # Extra data for use_gv_info recalculation
        "local_pose": local_pose,
        "camera_poses": camera_poses,
        "R_c02gv": R_c02gv,
        "query_view_idx": query_view_idx,
        # Pre-downsample data for label restoration
        "points_before_downsample": points_before_downsample,
        "colors_before_downsample": colors_before_downsample,
        # Parameters used for DP inference (for consistent delete mask application)
        "conf_thresh": conf_thresh,
        "bbox_scale": bbox_scale,
    }


# -------------------------------------------------------------------------
# DP Inference
# -------------------------------------------------------------------------


def run_dp_inference(
    dp_model: torch.nn.Module,
    points: np.ndarray,
    condition_points: np.ndarray,
    device: str = "cuda",
) -> Dict[str, np.ndarray]:
    """Run DP model inference."""
    points_t = torch.from_numpy(points).float().unsqueeze(0).to(device)
    cond_t = torch.from_numpy(condition_points).float().unsqueeze(0).to(device)

    batch = {
        "points": points_t,
        "condition_points": cond_t,
    }

    with torch.no_grad():
        _, _, predictions = dp_model(batch, is_training=False)

    probs = predictions["probs"].squeeze(0).cpu().numpy()
    pred_labels = predictions["pred_labels"].squeeze(0).cpu().numpy()
    if probs.shape != (len(points),) or not np.isfinite(probs).all():
        raise ValueError("DP produced invalid point probabilities")

    return {
        "probs": probs,
        "pred_labels": pred_labels,
    }



from .weights import load_dp as load_dp_model
