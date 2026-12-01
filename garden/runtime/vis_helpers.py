import numpy as np


def _flatten_points_colors(
    points_vhw3,
    images_vhw3,
    view_mask=None,
    center=None,
    filter_z: bool = True,
    confs_vhw=None,
    conf_thresh: float = None,
):
    pts = points_vhw3.reshape(-1, 3)
    cols = images_vhw3.reshape(-1, 3)
    if cols.max() <= 1.0:
        cols = (np.clip(cols, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        cols = cols.astype(np.uint8)

    if view_mask is not None:
        mask_flat = view_mask.reshape(-1).astype(bool)
    else:
        mask_flat = np.ones((pts.shape[0],), dtype=bool)

    valid_mask = np.isfinite(pts).all(axis=1) & mask_flat
    if filter_z:
        valid_mask = valid_mask & (pts[:, 2] > 0.01)
    if confs_vhw is not None and conf_thresh is not None:
        confs_flat = confs_vhw.reshape(-1)
        conf_mask = np.isfinite(confs_flat) & (confs_flat > conf_thresh)
        valid_mask = valid_mask & conf_mask
    pts_vis = pts[valid_mask]
    if center is not None:
        pts_vis = pts_vis - center
    return pts_vis, cols[valid_mask]


def _flatten_points_colors_with_mask(
    points_vhw3,
    images_vhw3,
    view_mask=None,
    center=None,
    filter_z: bool = True,
    confs_vhw=None,
    conf_thresh: float = None,
):
    pts = points_vhw3.reshape(-1, 3)
    cols = images_vhw3.reshape(-1, 3)
    if cols.max() <= 1.0:
        cols = (np.clip(cols, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        cols = cols.astype(np.uint8)

    if view_mask is not None:
        mask_flat = view_mask.reshape(-1).astype(bool)
    else:
        mask_flat = np.ones((pts.shape[0],), dtype=bool)

    valid_mask = np.isfinite(pts).all(axis=1) & mask_flat
    if filter_z:
        valid_mask = valid_mask & (pts[:, 2] > 0.01)
    if confs_vhw is not None and conf_thresh is not None:
        confs_flat = confs_vhw.reshape(-1)
        conf_mask = np.isfinite(confs_flat) & (confs_flat > conf_thresh)
        valid_mask = valid_mask & conf_mask

    pts_vis = pts[valid_mask]
    if center is not None:
        pts_vis = pts_vis - center
    return pts_vis, cols[valid_mask], valid_mask


def _compute_default_conf_thresh(confs_vhw: np.ndarray):
    confs_flat = confs_vhw.reshape(-1)
    confs_flat = confs_flat[np.isfinite(confs_flat)]
    confs_flat = confs_flat[confs_flat > 1.05]
    if confs_flat.size == 0:
        return None
    return float(np.percentile(confs_flat, 10.0))


def _compute_view_mask(view_idx: int, V: int, H: int, W: int):
    mask = np.zeros((V, H, W), dtype=bool)
    mask[view_idx] = True
    return mask
