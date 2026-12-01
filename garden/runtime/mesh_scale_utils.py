"""
Mesh Scale Optimization Utilities.

After DP inference identifies which points belong to the object, we use
the object point cloud's Y-extent (height in GV coordinates) to compute
a uniform scale correction factor for the mesh.

GV coordinate convention: +Y is gravity (downward).
- Floor / ground → largest Y values
- Object top → smallest Y values
- Object height = max_Y - min_Y of object points
"""

from typing import Dict, Optional, Tuple

import numpy as np


def compute_height_based_scale(
    object_points_gv: np.ndarray,
    mesh_verts_gv: np.ndarray,
    floor_y: Optional[float] = None,
    use_floor: bool = False,
) -> Dict[str, float]:
    """Compute a uniform scale correction factor based on Y-axis height.

    Plan A (default, ``use_floor=False``):
        Compare the Y-extent of the DP-identified object point cloud against
        the Y-extent of the mesh vertices.  ``scale = pc_height / mesh_height``

    Plan B (``use_floor=True``, requires ``floor_y``):
        Use the floor Y level as the reference bottom.
        ``scale = (floor_y - min_object_y) / (floor_y - min_mesh_y)``

    Args:
        object_points_gv: (N, 3) object points in GV coordinates.
        mesh_verts_gv: (M, 3) mesh vertices in GV coordinates.
        floor_y: Optional floor Y level (only used when *use_floor* is True).
        use_floor: Whether to use floor as the bottom reference.

    Returns:
        Dictionary with:
            - ``scale_factor``: uniform scale correction factor
            - ``object_height``: measured height from point cloud
            - ``mesh_height``: current mesh height
            - ``object_y_range``: (min_y, max_y) of object points
            - ``mesh_y_range``: (min_y, max_y) of mesh vertices
    """
    if object_points_gv.shape[0] == 0:
        return {
            "scale_factor": 1.0,
            "object_height": 0.0,
            "mesh_height": 0.0,
            "object_y_range": (0.0, 0.0),
            "mesh_y_range": (0.0, 0.0),
        }

    obj_y_min = float(np.min(object_points_gv[:, 1]))
    obj_y_max = float(np.max(object_points_gv[:, 1]))
    mesh_y_min = float(np.min(mesh_verts_gv[:, 1]))
    mesh_y_max = float(np.max(mesh_verts_gv[:, 1]))

    if use_floor and floor_y is not None:
        # Plan B: use floor as bottom reference
        object_height = floor_y - obj_y_min
        mesh_height = floor_y - mesh_y_min
    else:
        # Plan A: pure Y-extent comparison
        object_height = obj_y_max - obj_y_min
        mesh_height = mesh_y_max - mesh_y_min

    # Avoid division by zero or degenerate cases
    if mesh_height < 1e-6:
        scale_factor = 1.0
    else:
        scale_factor = object_height / mesh_height

    return {
        "scale_factor": float(scale_factor),
        "object_height": float(object_height),
        "mesh_height": float(mesh_height),
        "object_y_range": (obj_y_min, obj_y_max),
        "mesh_y_range": (mesh_y_min, mesh_y_max),
    }


def _bottom_pivot(verts):
    return np.array([verts[:, 0].mean(), verts[:, 1].max(), verts[:, 2].mean()], dtype=verts.dtype)


def _center_pivot(verts):
    return np.mean(verts, axis=0)


_SCALE_ANCHORS = {"bottom": _bottom_pivot, "center": _center_pivot}


def apply_scale_to_mesh_gv(
    mesh_verts_gv: np.ndarray,
    scale_factor: float,
    anchor: str = "bottom",
) -> np.ndarray:
    """Apply uniform scale to mesh vertices in GV space.

    Args:
        mesh_verts_gv: (M, 3) mesh vertices in GV coordinates.
        scale_factor: uniform scale factor to apply.
        anchor: scale anchor point.
            ``"bottom"`` – keep the bottom (max-Y) of the mesh fixed.
            ``"center"`` – keep the center of the mesh fixed.

    Returns:
        Scaled mesh vertices (M, 3).
    """
    if anchor not in _SCALE_ANCHORS:
        raise ValueError(f"Unknown scale anchor: {anchor}")
    if not np.isfinite(scale_factor) or scale_factor <= 0:
        raise ValueError("Mesh scale factor must be finite and positive")
    if abs(scale_factor - 1.0) < 1e-6:
        return mesh_verts_gv.copy()

    verts = mesh_verts_gv.copy()

    pivot = _SCALE_ANCHORS[anchor](verts)

    verts = pivot + (verts - pivot) * scale_factor
    return verts


def get_object_points_from_dp(
    dp_data: dict,
    dp_restored_probs: np.ndarray,
    prob_threshold: float,
) -> np.ndarray:
    """Extract DP-identified object points in GV coordinates.

    ``dp_data["points_before_downsample"]`` is in normalised space.
    We de-normalise using ``center`` and ``std`` to get GV coordinates.

    Args:
        dp_data: Dictionary returned by ``prepare_dp_input``.
        dp_restored_probs: Per-point object probabilities (same length as
            ``dp_data["points_before_downsample"]``).
        prob_threshold: Probability threshold for classifying a point as
            belonging to the object.

    Returns:
        (N_obj, 3) object points in GV coordinates.
    """
    points_norm = dp_data["points_before_downsample"]
    center = dp_data["center"]
    std = dp_data["std"]

    object_mask = dp_restored_probs > prob_threshold
    if object_mask.sum() == 0:
        return np.zeros((0, 3), dtype=np.float32)

    object_points_norm = points_norm[object_mask]
    object_points_gv = object_points_norm * (std + 1e-8) + center
    return object_points_gv.astype(np.float32)
