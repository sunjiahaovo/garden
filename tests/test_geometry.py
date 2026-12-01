import unittest
import numpy as np
from garden.runtime.mesh_scale_utils import apply_scale_to_mesh_gv, compute_height_based_scale, get_object_points_from_dp
from garden.runtime.vis_helpers import _flatten_points_colors, _flatten_points_colors_with_mask


class GeometryTests(unittest.TestCase):
    def test_gv_bottom_anchor_and_center_anchor(self):
        vertices = np.array([[-1, 0, -1], [1, 0, 1], [-1, 2, -1], [1, 2, 1]], dtype=np.float32)
        bottom = apply_scale_to_mesh_gv(vertices, 2.0, anchor="bottom")
        self.assertEqual(bottom[:, 1].max(), 2.0)
        self.assertEqual(bottom[:, 1].min(), -2.0)
        centered = apply_scale_to_mesh_gv(vertices, 2.0, anchor="center")
        np.testing.assert_allclose(centered.mean(axis=0), vertices.mean(axis=0))
        for anchor, scale in (("unknown", 1.0), ("bottom", float("nan")), ("center", -1)):
            with self.assertRaises(ValueError):
                apply_scale_to_mesh_gv(vertices, scale, anchor)

    def test_dp_point_recovery_and_height_ratio(self):
        normalized = np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0]], dtype=np.float32)
        data = dict(points_before_downsample=normalized, center=np.array([2, 3, 4]), std=np.array([1, 2, 1]))
        recovered = get_object_points_from_dp(data, np.array([0.2, 0.9, 0.8]), 0.5)
        np.testing.assert_allclose(recovered, [[2, 5, 4], [2, 7, 4]])
        ratio = compute_height_based_scale(recovered, np.array([[0, 0, 0], [0, 1, 0]]))
        self.assertEqual(ratio["scale_factor"], 2.0)
        self.assertEqual(get_object_points_from_dp(data, np.zeros(3), 0.5).shape, (0, 3))

    def test_dp_filter_and_export_mask_keep_same_point_identity(self):
        points = np.array([[[[1, 2, 3], [4, 5, 6], [float("nan"), 0, 0]]]])
        colors = np.array([[[[50, 60, 70], [80, 90, 100], [100, 110, 120]]]], dtype=np.uint8)
        confidence = np.array([[[2, 0.5, 3]]])
        args = dict(filter_z=False, confs_vhw=confidence, conf_thresh=1.0)
        cropped, rgb = _flatten_points_colors(points, colors, **args)
        exported, exported_rgb, mask = _flatten_points_colors_with_mask(points, colors, **args)
        np.testing.assert_array_equal(mask, [True, False, False])
        np.testing.assert_array_equal(cropped, exported)
        np.testing.assert_array_equal(rgb, exported_rgb)


if __name__ == "__main__":
    unittest.main()
