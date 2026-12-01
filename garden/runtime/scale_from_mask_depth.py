from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.spatial.distance import cdist


def _max_pairwise_distance(points: np.ndarray, max_points: int = 3000) -> float:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        return 0.0
    if len(pts) > max_points:
        rng = np.random.default_rng(0)
        keep = rng.choice(len(pts), size=max_points, replace=False)
        pts = pts[keep]
    try:
        dists = cdist(pts, pts, metric="euclidean")
        return float(np.max(dists))
    except Exception:
        return 0.0


def _pixel_intrinsics(intrinsics: np.ndarray, h: int, w: int) -> Tuple[float, float, float, float]:
    k = np.asarray(intrinsics, dtype=np.float64)
    if k.shape != (3, 3):
        raise ValueError(f"intrinsics must be (3,3), got {k.shape}")
    fx = float(k[0, 0])
    fy = float(k[1, 1])
    cx = float(k[0, 2])
    cy = float(k[1, 2])
    if fx < 10.0 and fy < 10.0:
        fx *= float(w)
        fy *= float(h)
        cx *= float(w)
        cy *= float(h)
    return fx, fy, cx, cy


def estimate_mesh_scale_from_mask_depth(
    *,
    mask: np.ndarray,
    depth_map: np.ndarray,
    intrinsics: np.ndarray,
    mesh_vertices: np.ndarray,
    default_scale: float = 1.0,
    min_points: int = 20,
    clamp_range: Tuple[float, float] = (0.05, 20.0),
) -> Tuple[float, Dict[str, Any]]:
    m = np.asarray(mask)
    d = np.asarray(depth_map, dtype=np.float64)
    verts = np.asarray(mesh_vertices, dtype=np.float64)

    if m.ndim != 2:
        raise ValueError(f"mask must be HxW, got shape={m.shape}")
    if d.ndim != 2:
        raise ValueError(f"depth_map must be HxW, got shape={d.shape}")
    if d.shape != m.shape:
        raise ValueError(f"mask/depth shape mismatch: mask={m.shape}, depth={d.shape}")

    m = m > 0
    ys, xs = np.where(m)
    if len(xs) < min_points:
        return float(default_scale), {
            "reason": "too_few_mask_pixels",
            "num_mask_pixels": int(len(xs)),
        }

    z = d[ys, xs]
    valid = np.isfinite(z) & (z > 1e-6)
    ys = ys[valid]
    xs = xs[valid]
    z = z[valid]
    if len(z) < min_points:
        return float(default_scale), {
            "reason": "too_few_valid_depth",
            "num_valid_depth": int(len(z)),
        }

    q_lo, q_hi = np.quantile(z, [0.02, 0.98])
    keep = (z >= q_lo) & (z <= q_hi)
    ys = ys[keep]
    xs = xs[keep]
    z = z[keep]
    if len(z) < min_points:
        return float(default_scale), {
            "reason": "too_few_after_depth_trim",
            "num_after_trim": int(len(z)),
        }

    h, w = m.shape
    fx, fy, cx, cy = _pixel_intrinsics(intrinsics, h, w)
    if fx <= 1e-6 or fy <= 1e-6:
        return float(default_scale), {
            "reason": "invalid_intrinsics",
            "fx": float(fx),
            "fy": float(fy),
        }

    x_pts = (xs.astype(np.float64) - cx) * z / fx
    y_pts = (ys.astype(np.float64) - cy) * z / fy
    pts_cam = np.stack([x_pts, y_pts, z], axis=1)

    depth_diameter = _max_pairwise_distance(pts_cam)
    mesh_diameter = _max_pairwise_distance(verts)
    if mesh_diameter <= 1e-8 or depth_diameter <= 1e-8:
        return float(default_scale), {
            "reason": "invalid_diameter",
            "depth_diameter": float(depth_diameter),
            "mesh_diameter": float(mesh_diameter),
        }

    raw_scale = float(depth_diameter / mesh_diameter)
    min_scale, max_scale = float(clamp_range[0]), float(clamp_range[1])
    scale = float(np.clip(raw_scale, min_scale, max_scale))

    return scale, {
        "reason": "ok",
        "num_mask_pixels": int(m.sum()),
        "num_valid_depth": int(len(z)),
        "depth_diameter": float(depth_diameter),
        "mesh_diameter": float(mesh_diameter),
        "raw_scale": float(raw_scale),
        "clamped_scale": float(scale),
    }
