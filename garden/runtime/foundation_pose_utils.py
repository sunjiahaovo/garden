import os
import numpy as np
import torch
import trimesh
import nvdiffrast.torch as dr

from FoundationPose.estimater import FoundationPose, ScorePredictor, PoseRefinePredictor

from .device_utils import _normalize_device, _cuda_index_from_device
from .io_utils import ensure_dir
from .sam3d_utils import extract_trimesh_from_sam3d


def setup_foundation_pose(mesh: trimesh.Trimesh, debug_dir: str, device: str, weights_dir: str) -> FoundationPose:
    cuda_idx = _cuda_index_from_device(device)
    if cuda_idx is not None:
        torch.cuda.set_device(cuda_idx)
    scorer = ScorePredictor(weights_dir)
    refiner = PoseRefinePredictor(weights_dir)
    glctx = dr.RasterizeCudaContext()
    est = FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        glctx=glctx,
        debug_dir=debug_dir,
    )
    return est


def run_foundation_pose(
    estimator: FoundationPose,
    rgb: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    intrinsics: np.ndarray,
    iteration: int = 8,
) -> np.ndarray:
    H, W = rgb.shape[:2]
    rgb = rgb.astype(np.uint8)
    depth = depth.astype(np.float64)
    mask = mask.astype(np.uint8)

    K = intrinsics.copy().astype(np.float64)
    if K[0, 0] < 10:
        K[0] *= W
        K[1] *= H

    pose = estimator.register(
        K=K,
        rgb=rgb,
        depth=depth,
        ob_mask=mask,
        iteration=iteration,
    )
    return pose


def run_foundation_pose_from_outputs(
    *,
    outputs: dict,
    image: np.ndarray,
    depth_np: np.ndarray,
    mask_np: np.ndarray,
    intr_np: np.ndarray,
    out_dir: str,
    fp_iter: int,
    fp_device: str,
    weights_dir: str,
    selected_index: int | None = None,
    selected_image_path: str | None = None,
):
    logs = []
    fp_device = _normalize_device(fp_device)
    logs.append("Running FoundationPose...")

    # Debug info
    print(f"[DEBUG FP] image shape: {image.shape}, dtype: {image.dtype}")
    print(f"[DEBUG FP] depth shape: {depth_np.shape}, dtype: {depth_np.dtype}, range: [{depth_np.min():.4f}, {depth_np.max():.4f}]")
    print(f"[DEBUG FP] mask shape: {mask_np.shape}, sum: {mask_np.sum()}")
    print(f"[DEBUG FP] intrinsics:\n{intr_np}")

    mesh = extract_trimesh_from_sam3d(outputs, apply_scale=True)
    print(f"[DEBUG FP] mesh vertices (P3D) range: min={mesh.vertices.min(axis=0)}, max={mesh.vertices.max(axis=0)}")
    mesh_init_path = os.path.join(out_dir, "mesh_init.ply")
    mesh.export(mesh_init_path)

    # CRITICAL: Convert mesh from P3D to CV coordinate system before Foundation Pose
    # P3D: +X Left, +Y Up, +Z Forward (towards observer)
    # CV:  +X Right, +Y Down, +Z Forward
    # Transform: rotate 180° around Z axis (flip X and Y)
    R_p3d_to_cv = np.array(
        [
            [-1, 0, 0],
            [0, -1, 0],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )
    mesh_cv = mesh.copy()
    mesh_cv.vertices = mesh.vertices @ R_p3d_to_cv.T  # Apply rotation to vertices
    print(f"[DEBUG FP] mesh vertices (CV) range: min={mesh_cv.vertices.min(axis=0)}, max={mesh_cv.vertices.max(axis=0)}")

    debug_dir = ensure_dir(os.path.join(out_dir, "foundation_pose_debug"))
    estimator = setup_foundation_pose(mesh_cv, debug_dir=debug_dir, device=fp_device, weights_dir=weights_dir)
    local_pose = run_foundation_pose(
        estimator=estimator,
        rgb=image,
        depth=depth_np,
        mask=mask_np,
        intrinsics=intr_np,
        iteration=int(fp_iter),
    )
    print(f"[DEBUG FP] local_pose:\n{local_pose}")
    if local_pose.shape != (4, 4) or not np.isfinite(local_pose).all():
        raise ValueError("FoundationPose returned an invalid pose")

    transformed_mesh = mesh_cv.copy()
    transformed_mesh.apply_transform(local_pose)
    transformed_mesh_path = os.path.join(out_dir, "mesh_transformed.ply")
    transformed_mesh.export(transformed_mesh_path)

    results = {
        "local_pose": local_pose,
        "intrinsics": intr_np,
        "mesh_vertices_count": len(mesh.vertices),
        "mesh_faces_count": len(mesh.faces),
    }
    if selected_index is not None:
        results["selected_index"] = int(selected_index)
    if selected_image_path:
        results["selected_image_path"] = str(selected_image_path)
    results_path = os.path.join(out_dir, "foundation_pose_results.pt")
    torch.save(results, results_path)
    logs.append(f"Saved FoundationPose results: {results_path}")
    return "\n".join(logs)
