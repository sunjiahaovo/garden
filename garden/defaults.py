"""Inference defaults inherited from the source pipeline."""
DEFAULT_BBOX_SCALE = 1.5
DEFAULT_VOXEL_SIZE = 0.1
DEFAULT_DP_PROB_THRESH = 0.5
DEFAULT_GS_OPACITY_SCALE = 10.0
PROCESS_RES = 504
PROCESS_METHOD = "upper_bound_resize"
FP_ITERATIONS = 5
OBJECT_Y_OFFSET = -0.1
STAGES = ("images", "reconstruction", "objects", "poses", "disentanglement", "export")

