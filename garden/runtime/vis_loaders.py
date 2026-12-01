import torch


def load_pipeline_results(pt_path: str) -> dict:
    return torch.load(pt_path, map_location="cpu", weights_only=False)


def load_foundation_pose_results(pt_path: str) -> dict:
    return torch.load(pt_path, map_location="cpu", weights_only=False)


def load_sam3d_output(pt_path: str) -> dict:
    return torch.load(pt_path, map_location="cpu", weights_only=False)
