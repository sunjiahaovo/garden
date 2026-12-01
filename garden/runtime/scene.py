import os
from typing import Optional, List, Dict, Any
import numpy as np
import torch
import trimesh
from PIL import Image
from .device_utils import _cuda_index_from_device
from .dp_utils import load_dp_model, prepare_dp_input, run_dp_inference, restore_labels_to_original, get_mesh_vertices_in_gv
from .vis_helpers import _compute_default_conf_thresh, _flatten_points_colors, _flatten_points_colors_with_mask
from .vis_loaders import load_pipeline_results, load_sam3d_output, load_foundation_pose_results
from .mesh_scale_utils import get_object_points_from_dp, compute_height_based_scale, apply_scale_to_mesh_gv
from .foundation_pose_utils import run_foundation_pose_from_outputs
from garden.defaults import DEFAULT_BBOX_SCALE, DEFAULT_VOXEL_SIZE, DEFAULT_DP_PROB_THRESH
from garden.log import logger
_log_step = logger.info
def _sanitize_scene_name(name: str) -> str:
    if not name:
        return "sequence"
    out = []
    for ch in str(name):
        if ch.isalnum() or ch in ("-", "_"):
            out.append(ch)
        else:
            out.append("_")
    text = "".join(out).strip("_")
    return text or "sequence"

def _infer_scene_name_from_image_paths(image_paths: Optional[List[str]]) -> str:
    if not image_paths:
        return "sequence"
    first = str(image_paths[0])
    if "#" in first:
        pt_path = first.split("#", 1)[0]
        return _sanitize_scene_name(os.path.splitext(os.path.basename(pt_path))[0])
    parent = os.path.basename(os.path.dirname(first))
    if parent:
        return _sanitize_scene_name(parent)
    return _sanitize_scene_name(os.path.splitext(os.path.basename(first))[0])

def _save_preprocessed_images_for_render(images_rgb: np.ndarray, image_paths: Optional[List[str]], out_dir: str):
    seq_name = _infer_scene_name_from_image_paths(image_paths)
    root_dir = os.path.join(out_dir, "render")
    pre_dir = os.path.join(root_dir, "preprocessed")
    rendered_dir = os.path.join(root_dir, "rendered")
    compare_dir = os.path.join(root_dir, "compare")
    os.makedirs(pre_dir, exist_ok=True)
    os.makedirs(rendered_dir, exist_ok=True)
    os.makedirs(compare_dir, exist_ok=True)

    saved_files: List[str] = []
    for idx in range(len(images_rgb)):
        img = images_rgb[idx]
        if img.dtype != np.uint8:
            if float(np.max(img)) <= 1.0:
                img = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                img = np.clip(img, 0.0, 255.0).astype(np.uint8)
        if img.ndim == 3 and img.shape[2] > 3:
            img = img[:, :, :3]
        out_name = f"view_{idx:04d}.png"
        out_path = os.path.join(pre_dir, out_name)
        Image.fromarray(img).save(out_path)
        saved_files.append(out_path)

    return {
        "sequence_name": seq_name,
        "root_dir": root_dir,
        "preprocessed_dir": pre_dir,
        "rendered_dir": rendered_dir,
        "compare_dir": compare_dir,
        "preprocessed_files": saved_files,
    }

def _quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = np.split(quat_wxyz, 4, axis=-1)
    ww = w * w
    xx = x * x
    yy = y * y
    zz = z * z
    wx = w * x
    wy = w * y
    wz = w * z
    xy = x * y
    xz = x * z
    yz = y * z
    rot = np.concatenate(
        [
            ww + xx - yy - zz, 2 * (xy - wz), 2 * (xz + wy),
            2 * (xy + wz), ww - xx + yy - zz, 2 * (yz - wx),
            2 * (xz - wy), 2 * (yz + wx), ww - xx - yy + zz,
        ],
        axis=-1,
    ).reshape(-1, 3, 3)
    return rot

def _covariance_from_scales_rotations(scales: np.ndarray, rotations_wxyz: np.ndarray) -> np.ndarray:
    rot = _quat_wxyz_to_rotmat(rotations_wxyz)
    diag = np.zeros((scales.shape[0], 3, 3), dtype=scales.dtype)
    diag[:, 0, 0] = scales[:, 0] ** 2
    diag[:, 1, 1] = scales[:, 1] ** 2
    diag[:, 2, 2] = scales[:, 2] ** 2
    cov = rot @ diag @ np.transpose(rot, (0, 2, 1))
    return cov

def _sh_dc_to_rgb(sh_dc: np.ndarray) -> np.ndarray:
    c0 = 0.28209479177387814
    return sh_dc * c0 + 0.5

def _build_gs_prune_mask(depths_vhw: Optional[np.ndarray], prune_by_depth_percent: float = 0.9):
    if depths_vhw is None:
        return None
    v, h, w = depths_vhw.shape
    mask = np.ones((v, h, w), dtype=bool)

    trim_h = int(8 / 256 * h)
    trim_w = int(8 / 256 * w)
    if trim_h > 0 and trim_w > 0:
        mask[:, :trim_h, :] = False
        mask[:, -trim_h:, :] = False
        mask[:, :, :trim_w] = False
        mask[:, :, -trim_w:] = False

    if prune_by_depth_percent is not None and prune_by_depth_percent < 1.0:
        depth_mask = np.zeros_like(mask)
        for i in range(v):
            depth_i = depths_vhw[i]
            valid = np.isfinite(depth_i)
            if not valid.any():
                continue
            thresh = np.quantile(depth_i[valid], prune_by_depth_percent)
            depth_mask[i] = depth_i <= thresh
        mask = mask & depth_mask

    return mask

def _build_gs_splats(
    da3_gs_world: Optional[Dict[str, np.ndarray]],
    da3_depths: Optional[np.ndarray],
    da3_R_c02gv: Optional[np.ndarray],
    point_type: str,
    base_mask: Optional[np.ndarray],
    delete_mask: Optional[np.ndarray],
    gs_opacity_scale: float,
):
    if da3_gs_world is None:
        return None

    means = da3_gs_world.get("means")
    scales = da3_gs_world.get("scales")
    rotations = da3_gs_world.get("rotations")
    harmonics = da3_gs_world.get("harmonics")
    opacities = da3_gs_world.get("opacities")
    if means is None or scales is None or rotations is None or harmonics is None or opacities is None:
        return None

    V = means.shape[0]
    HW = int(np.prod(means.shape[1:-1]))
    means_flat = means.reshape(-1, 3)
    scales_flat = scales.reshape(-1, 3)
    rotations_flat = rotations.reshape(-1, 4)
    harmonics_flat = harmonics.reshape(-1, harmonics.shape[-2], harmonics.shape[-1])
    if opacities.ndim == 3:
        opacities_flat = opacities.reshape(-1, 1)
    elif opacities.ndim == 4 and opacities.shape[-1] == 1:
        opacities_flat = opacities.reshape(-1, 1)
    else:
        opacities_flat = opacities.reshape(-1, opacities.shape[-1])

    view_ids_flat = np.repeat(np.arange(V, dtype=np.int32), HW)

    combined_mask = None
    gs_prune_mask = _build_gs_prune_mask(da3_depths, prune_by_depth_percent=0.9)
    if gs_prune_mask is not None:
        combined_mask = gs_prune_mask.reshape(-1)
    if base_mask is not None:
        combined_mask = base_mask if combined_mask is None else (combined_mask & base_mask)
    if delete_mask is not None:
        combined_mask = (~delete_mask) if combined_mask is None else (combined_mask & (~delete_mask))

    if combined_mask is not None:
        means_flat = means_flat[combined_mask]
        scales_flat = scales_flat[combined_mask]
        rotations_flat = rotations_flat[combined_mask]
        harmonics_flat = harmonics_flat[combined_mask]
        opacities_flat = opacities_flat[combined_mask]
        view_ids_flat = view_ids_flat[combined_mask]

    if means_flat.shape[0] == 0:
        return None

    if point_type == "gv_points" and da3_R_c02gv is not None:
        R = da3_R_c02gv.astype(np.float32)
        means_flat = (R @ means_flat.T).T

        sh_t = torch.from_numpy(harmonics_flat)
        R_t = torch.from_numpy(R).to(sh_t)
        from garden.models.da3.utils.sh_helpers import rotate_sh
        sh_rot = rotate_sh(sh_t, R_t[None, ...]).numpy()
        harmonics_flat = sh_rot

    dc = harmonics_flat[..., 0]
    rgbs = (np.clip(_sh_dc_to_rgb(dc), 0.0, 1.0) * 255.0).astype(np.uint8)

    opacities_out = opacities_flat
    if opacities_out.ndim == 1:
        opacities_out = opacities_out[:, None]
    opacities_out = np.clip(opacities_out * float(gs_opacity_scale), 0.0, 1.0)

    cov = _covariance_from_scales_rotations(scales_flat, rotations_flat)
    if point_type == "gv_points" and da3_R_c02gv is not None:
        R = da3_R_c02gv.astype(np.float32)
        cov = R[None, ...] @ cov @ R.T[None, ...]

    return means_flat, cov, rgbs, opacities_out, view_ids_flat

def _build_floor_plane_mesh(
    points_for_plane: Optional[np.ndarray],
    *,
    top_band_ratio: float = 0.2,
    min_peak_frac: float = 0.01,
    min_peak_count: int = 50,
):
    if points_for_plane is None or len(points_for_plane) == 0:
        return None
    y_vals = points_for_plane[:, 1]
    y_min = float(np.nanmin(y_vals))
    y_max = float(np.nanmax(y_vals))
    if not np.isfinite(y_min) or not np.isfinite(y_max):
        return None
    top_band = y_vals[y_vals >= (y_max - (y_max - y_min) * top_band_ratio)]
    if top_band.size == 0:
        top_band = y_vals
    bins = max(20, min(200, int(np.sqrt(top_band.size))))
    hist, edges = np.histogram(top_band, bins=bins)

    peak_thresh = max(min_peak_count, int(min_peak_frac * top_band.size))
    peak_idx = None
    for idx in range(hist.size - 1, -1, -1):
        if hist[idx] >= peak_thresh:
            peak_idx = idx
            break
    if peak_idx is None:
        peak_idx = int(np.argmax(hist))

    floor_y = float(0.5 * (edges[peak_idx] + edges[peak_idx + 1]))

    x_min, x_max = points_for_plane[:, 0].min(), points_for_plane[:, 0].max()
    z_min, z_max = points_for_plane[:, 2].min(), points_for_plane[:, 2].max()
    x_range = float(x_max - x_min)
    z_range = float(z_max - z_min)
    pad = 0.2 * max(x_range, z_range, 1.0)
    x_min, x_max = float(x_min - pad), float(x_max + pad)
    z_min, z_max = float(z_min - pad), float(z_max + pad)

    thickness = 0.02
    y_low = floor_y - thickness * 0.5
    y_high = floor_y + thickness * 0.5
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int32,
    )
    verts = np.array(
        [
            [x_min, y_low, z_min],
            [x_max, y_low, z_min],
            [x_max, y_low, z_max],
            [x_min, y_low, z_max],
            [x_min, y_high, z_min],
            [x_max, y_high, z_min],
            [x_max, y_high, z_max],
            [x_min, y_high, z_max],
        ],
        dtype=np.float32,
    )
    return {"vertices": verts, "faces": faces}

def _normalize_vertex_colors(colors: Optional[np.ndarray]):
    if colors is None:
        return None
    colors = np.asarray(colors)
    if colors.size == 0:
        return None
    if colors.dtype != np.uint8:
        max_val = float(colors.max()) if colors.size else 1.0
        if max_val <= 1.0:
            colors = (np.clip(colors, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            colors = np.clip(colors, 0.0, 255.0).astype(np.uint8)
    return colors

def _extract_mesh_vertex_colors(mesh) -> Optional[np.ndarray]:
    colors = None
    if hasattr(mesh, "vertex_attrs") and mesh.vertex_attrs is not None:
        colors = mesh.vertex_attrs[:, :3].detach().cpu().numpy()
    elif hasattr(mesh, "visual") and mesh.visual is not None:
        colors = getattr(mesh.visual, "vertex_colors", None)
    return _normalize_vertex_colors(colors)

def _run_foundation_pose_for_objects(out_dir: str, fp_iter: int, fp_device: str, weights_dir: str):
    pipeline_path = os.path.join(out_dir, "pipeline_results.pt")
    pipeline_results = torch.load(pipeline_path, weights_only=False)
    obj_list = pipeline_results.get("objects") or []
    for idx, obj in enumerate(obj_list):
        _log_step(f"obj{idx + 1} FP start")
        outputs_path = obj.get("sam3d_output_path")
        mask_np = obj.get("sam3_mask")
        obj_dir = obj.get("object_dir", out_dir)
        selected_index = int(obj.get("selected_index", pipeline_results.get("selected_index", 0)))

        outputs = torch.load(outputs_path, weights_only=False)

        images_np = pipeline_results["images"].numpy()
        image = images_np[selected_index]

        depths = pipeline_results.get("da3_depths")
        if depths.ndim == 4:
            depth_np = depths[0, selected_index].numpy()
        else:
            depth_np = depths[selected_index].numpy()

        if torch.is_tensor(mask_np):
            mask_np = mask_np.numpy().astype(np.uint8)
        else:
            mask_np = np.array(mask_np).astype(np.uint8)

        intr = pipeline_results["da3_intrinsics"]
        if intr.ndim == 4:
            intr_np = intr[0, selected_index].numpy()
        elif intr.ndim == 3:
            intr_np = intr[selected_index].numpy()
        else:
            intr_np = intr.numpy()

        selected_image_path = obj.get("selected_image_path", pipeline_results.get("selected_image_path", ""))

        run_foundation_pose_from_outputs(
            outputs=outputs,
            image=image,
            depth_np=depth_np,
            mask_np=mask_np,
            intr_np=intr_np,
            out_dir=obj_dir,
            fp_iter=int(fp_iter),
            fp_device=fp_device,
            weights_dir=weights_dir,
            selected_index=int(selected_index),
            selected_image_path=selected_image_path,
        )
        _log_step(f"obj{idx + 1} FP finished")

def _auto_delete_and_save(
    out_dir: str,
    dp_ckpt: str,
    device: str,
    save_scene: bool,
    gs_opacity_scale: float,
    use_da3_conf_filter: bool = True,
    enable_scale_optimization: bool = True,
):
    pipeline_results_path = os.path.join(out_dir, "pipeline_results.pt")
    pipeline_results = load_pipeline_results(pipeline_results_path)

    objects_meta = pipeline_results.get("objects") or []
    if not objects_meta:
        raise ValueError("No objects found in pipeline_results")

    da3_points_gv = pipeline_results["da3_points_gv"].numpy()
    if da3_points_gv.ndim == 5:
        da3_points_gv = da3_points_gv[0]

    images_rgb = pipeline_results["images"].numpy()
    if images_rgb.ndim == 5:
        images_rgb = images_rgb[0]

    image_paths = pipeline_results.get("image_paths") or []
    render_export_info = _save_preprocessed_images_for_render(images_rgb, image_paths, out_dir)

    da3_depth_confs = pipeline_results.get("da3_depth_confs")
    if da3_depth_confs is not None:
        da3_depth_confs = da3_depth_confs.numpy()
        if da3_depth_confs.ndim == 4:
            da3_depth_confs = da3_depth_confs[0]

    da3_depths = pipeline_results.get("da3_depths")
    if da3_depths is not None:
        da3_depths = da3_depths.numpy()
        if da3_depths.ndim == 4:
            da3_depths = da3_depths[0]

    da3_R_c02gv = pipeline_results.get("da3_R_c02gv")
    if da3_R_c02gv is not None:
        da3_R_c02gv = da3_R_c02gv.numpy()
        if da3_R_c02gv.ndim == 3:
            da3_R_c02gv = da3_R_c02gv[0]

    da3_gv_camera_poses = pipeline_results.get("da3_gv_camera_poses")
    if da3_gv_camera_poses is not None:
        da3_gv_camera_poses = da3_gv_camera_poses.numpy()
        if da3_gv_camera_poses.ndim == 4:
            da3_gv_camera_poses = da3_gv_camera_poses[0]

    da3_intrinsics = pipeline_results.get("da3_intrinsics")
    if da3_intrinsics is not None:
        da3_intrinsics = da3_intrinsics.numpy()
        if da3_intrinsics.ndim == 4:
            da3_intrinsics = da3_intrinsics[0]

    da3_gs_world = None
    if pipeline_results.get("da3_gs_world") is not None:
        gs_world = pipeline_results["da3_gs_world"]
        da3_gs_world = {
            k: (v.numpy() if isinstance(v, torch.Tensor) else v)
            for k, v in gs_world.items()
        }

    dp_conf_thresh = _compute_default_conf_thresh(da3_depth_confs) if da3_depth_confs is not None else None
    default_conf_thresh = dp_conf_thresh if use_da3_conf_filter else None

    cuda_idx = _cuda_index_from_device(device)
    if cuda_idx is not None:
        torch.cuda.set_device(cuda_idx)

    dp_model = load_dp_model(dp_ckpt, device=device)

    global_delete_masks = {}
    global_delete_conf = {}
    dp_data_by_obj = {}
    dp_restored_probs_by_obj = {}
    scale_factor_by_obj = {}

    for obj in objects_meta:
        obj_id = int(obj.get("object_id", 0))
        _log_step(f"obj{obj_id} DP start")
        sam3d_output_path = obj.get("sam3d_output_path")
        fp_path = obj.get("foundation_pose_path") or os.path.join(obj.get("object_dir", out_dir), "foundation_pose_results.pt")
        fp_results = load_foundation_pose_results(fp_path)
        local_pose = fp_results["local_pose"]
        sam3d_output = load_sam3d_output(sam3d_output_path)

        query_view_idx = int(obj.get("selected_index", pipeline_results.get("selected_index", 0)))
        dp_data = prepare_dp_input(
            pipeline_results,
            sam3d_output,
            local_pose,
            bbox_scale=DEFAULT_BBOX_SCALE,
            voxel_size=DEFAULT_VOXEL_SIZE,
            condition_points_num=4096,
            conf_thresh=dp_conf_thresh,
            query_view_idx_override=query_view_idx,
            use_gv_info=True,
        )
        dp_data_by_obj[obj_id] = dp_data

        dp_predictions = run_dp_inference(
            dp_model,
            dp_data["points"],
            dp_data["condition_points"],
            device=device,
        )

        _, dp_restored_probs = restore_labels_to_original(
            dp_data["points_before_downsample"],
            dp_data["points"],
            dp_predictions["pred_labels"],
            dp_predictions["probs"],
        )

        pts_original, _, valid_mask = _flatten_points_colors_with_mask(
            da3_points_gv,
            images_rgb,
            view_mask=None,
            center=None,
            filter_z=False,
            confs_vhw=da3_depth_confs,
            conf_thresh=dp_data["conf_thresh"],
        )

        if obj_id not in global_delete_masks or global_delete_masks[obj_id].shape[0] != valid_mask.shape[0]:
            global_delete_masks[obj_id] = np.zeros_like(valid_mask, dtype=bool)
            global_delete_conf[obj_id] = dp_data["conf_thresh"]

        mesh_verts_gv = dp_data["mesh_verts_gv"]
        bbox_min = mesh_verts_gv.min(axis=0)
        bbox_max = mesh_verts_gv.max(axis=0)
        bbox_center = (bbox_min + bbox_max) * 0.5
        bbox_half = (bbox_max - bbox_min) * 0.5 * dp_data["bbox_scale"]
        bbox_min = bbox_center - bbox_half
        bbox_max = bbox_center + bbox_half

        in_bbox = (
            (pts_original[:, 0] >= bbox_min[0]) & (pts_original[:, 0] <= bbox_max[0]) &
            (pts_original[:, 1] >= bbox_min[1]) & (pts_original[:, 1] <= bbox_max[1]) &
            (pts_original[:, 2] >= bbox_min[2]) & (pts_original[:, 2] <= bbox_max[2])
        )

        if in_bbox.sum() != len(dp_restored_probs):
            raise ValueError(f"Object {obj_id}: DP crop and restored probabilities disagree")
        if in_bbox.sum() == len(dp_restored_probs):
            thresh = DEFAULT_DP_PROB_THRESH
            bbox_indices = np.where(in_bbox)[0]
            dp_delete_mask = dp_restored_probs > thresh
            valid_indices = np.where(valid_mask)[0]
            global_delete_masks[obj_id][valid_indices[bbox_indices[dp_delete_mask]]] = True
        dp_restored_probs_by_obj[obj_id] = dp_restored_probs
        _log_step(f"obj{obj_id} DP finished")

    if enable_scale_optimization:
        _log_step("post-DP scale optimization start")
        for obj in objects_meta:
            obj_id = int(obj.get("object_id", 0))
            dp_data = dp_data_by_obj.get(obj_id)
            dp_restored_probs = dp_restored_probs_by_obj.get(obj_id)
            if dp_data is None or dp_restored_probs is None:
                continue
            try:
                object_points_gv = get_object_points_from_dp(
                    dp_data,
                    dp_restored_probs,
                    prob_threshold=DEFAULT_DP_PROB_THRESH,
                )
                mesh_verts_gv = dp_data.get("mesh_verts_gv")
                if mesh_verts_gv is None or object_points_gv.shape[0] < 10:
                    _log_step(f"obj{obj_id} scale opt skipped (insufficient points)")
                    continue
                scale_info = compute_height_based_scale(object_points_gv, mesh_verts_gv)
                sf = float(scale_info.get("scale_factor", 1.0))
                scale_factor_by_obj[obj_id] = sf
                _log_step(
                    f"obj{obj_id} scale opt factor={sf:.3f} "
                    f"pc_h={scale_info.get('object_height', 0.0):.4f} "
                    f"mesh_h={scale_info.get('mesh_height', 0.0):.4f}"
                )
            except Exception as e:
                raise RuntimeError(f"Object {obj_id}: post-DP scale optimization failed") from e
        _log_step("post-DP scale optimization finished")
    else:
        _log_step("post-DP scale optimization disabled")

    combined_global_mask = None
    _, _, valid_mask = _flatten_points_colors_with_mask(
        da3_points_gv,
        images_rgb,
        view_mask=None,
        center=None,
        filter_z=False,
        confs_vhw=da3_depth_confs,
        conf_thresh=default_conf_thresh,
    )

    # Keep DP confidence filtering only inside each object's DP bbox on the
    # visualization/export path, so background is not globally filtered.
    if dp_conf_thresh is not None and da3_depth_confs is not None:
        pts_flat_all = da3_points_gv.reshape(-1, 3)
        conf_flat = da3_depth_confs.reshape(-1)
        conf_ok_mask = np.isfinite(conf_flat) & (conf_flat > float(dp_conf_thresh))
        if conf_ok_mask.shape[0] == valid_mask.shape[0]:
            dp_bbox_region_mask = np.zeros_like(valid_mask, dtype=bool)
            for obj in objects_meta:
                obj_id = int(obj.get("object_id", 0))
                dp_data = dp_data_by_obj.get(obj_id)
                if dp_data is None:
                    continue
                mesh_verts_gv = dp_data.get("mesh_verts_gv")
                bbox_scale = float(dp_data.get("bbox_scale", DEFAULT_BBOX_SCALE))
                if mesh_verts_gv is None:
                    continue

                bbox_min = mesh_verts_gv.min(axis=0)
                bbox_max = mesh_verts_gv.max(axis=0)
                bbox_center = (bbox_min + bbox_max) * 0.5
                bbox_half = (bbox_max - bbox_min) * 0.5 * bbox_scale
                bbox_min = bbox_center - bbox_half
                bbox_max = bbox_center + bbox_half

                in_bbox = (
                    (pts_flat_all[:, 0] >= bbox_min[0]) & (pts_flat_all[:, 0] <= bbox_max[0]) &
                    (pts_flat_all[:, 1] >= bbox_min[1]) & (pts_flat_all[:, 1] <= bbox_max[1]) &
                    (pts_flat_all[:, 2] >= bbox_min[2]) & (pts_flat_all[:, 2] <= bbox_max[2])
                )
                dp_bbox_region_mask = dp_bbox_region_mask | in_bbox

            # Only enforce confidence in DP bbox regions; keep background unchanged.
            valid_mask = valid_mask & ((~dp_bbox_region_mask) | conf_ok_mask)

    pts_flat = da3_points_gv.reshape(-1, 3)
    cols_flat = images_rgb.reshape(-1, 3)
    if cols_flat.max() <= 1.0:
        cols_flat = (np.clip(cols_flat, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        cols_flat = cols_flat.astype(np.uint8)

    pts_original = pts_flat[valid_mask]
    cols_original = cols_flat[valid_mask]

    for mask in global_delete_masks.values():
        if mask.shape[0] != valid_mask.shape[0]:
            raise ValueError("DP mask length does not match scene points")
        combined_global_mask = mask.copy() if combined_global_mask is None else (combined_global_mask | mask)

    visibility_mask_full = valid_mask.copy()
    if combined_global_mask is not None:
        visibility_mask_full = visibility_mask_full & (~combined_global_mask)

    valid_indices = np.where(valid_mask)[0]
    visibility_mask_filtered = visibility_mask_full[valid_indices]
    pts_vis = pts_original[visibility_mask_filtered]
    cols_vis = cols_original[visibility_mask_filtered]

    floor_meshes = None
    floor_mesh = _build_floor_plane_mesh(pts_vis)
    if floor_mesh is not None:
        floor_meshes = [floor_mesh]

    gs_splats = None
    if da3_gs_world is not None:
        splats = _build_gs_splats(
            da3_gs_world,
            da3_depths,
            da3_R_c02gv,
            "gv_points",
            valid_mask,
            combined_global_mask,
            gs_opacity_scale=gs_opacity_scale,
        )
        if splats is not None:
            centers, covariances, rgbs, opacities, gs_vids = splats
            gs_splats = {
                "centers": centers.astype(np.float32),
                "covariances": covariances.astype(np.float32),
                "rgbs": rgbs.astype(np.uint8),
                "opacities": opacities.astype(np.float32),
                "view_ids": gs_vids.astype(np.int32),
            }

    object_meshes = []
    for obj in objects_meta:
        obj_id = int(obj.get("object_id", 0))
        sam3d_output_path = obj.get("sam3d_output_path")
        sam3d_output = load_sam3d_output(sam3d_output_path)
        scale_source = str(sam3d_output.get("scale_source", "unknown"))
        _log_step(f"obj{obj_id} scale_source={scale_source}")
        mesh = sam3d_output["mesh"][0]
        mesh_colors = _extract_mesh_vertex_colors(mesh)
        if hasattr(mesh, "faces_list"):
            faces = mesh.faces_list()[0].detach().cpu().numpy()
        else:
            faces = mesh.faces.detach().cpu().numpy()

        dp_data = dp_data_by_obj[obj_id]
        verts_world = dp_data["mesh_verts_gv"].astype(np.float32)
        if enable_scale_optimization:
            sf = scale_factor_by_obj.get(obj_id)
            if sf is not None and abs(float(sf) - 1.0) > 0.01:
                verts_world = apply_scale_to_mesh_gv(verts_world, float(sf), anchor="bottom").astype(np.float32)

        object_meshes.append(
            {
                "name": obj.get("name", f"obj_{obj_id:03d}"),
                "object_id": obj_id,
                "vertices": verts_world.astype(np.float32),
                "faces": faces.copy(),
                "vertex_colors": mesh_colors,
                "mesh_in_world": True,
            }
        )

    if not save_scene:
        return None

    save_dict = {
        "timestamp": "auto",
        "point_cloud": {"points": pts_vis, "colors": cols_vis},
        "visibility_mask": visibility_mask_full,
        "visibility_mask_filtered": visibility_mask_filtered,
        "original_point_cloud": {"points": pts_original, "colors": cols_original},
        "gaussian_splats": gs_splats,
        "object_meshes": object_meshes,
        "floor_meshes": floor_meshes,
        "image_paths": image_paths,
        "scene_render": render_export_info,
        "image_size_hw": tuple(int(v) for v in images_rgb[0].shape[:2]) if len(images_rgb) > 0 else None,
        "da3_gv_camera_poses": da3_gv_camera_poses,
        "da3_intrinsics": da3_intrinsics,
    }
    if len(object_meshes) == 1:
        save_dict["object_mesh"] = object_meshes[0]

    save_path = os.path.join(out_dir, "scene_data_auto.pt")
    torch.save(save_dict, save_path)
    print(f"[Auto] Saved scene data: {save_path}")
    return save_path
