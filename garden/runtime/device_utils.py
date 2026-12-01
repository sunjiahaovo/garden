import torch

def _normalize_device(device):
    value = torch.device(device)
    if value.type != "cuda" or value.index is None:
        raise ValueError(f"An explicit CUDA device is required: {device}")
    if not torch.cuda.is_available() or value.index >= torch.cuda.device_count():
        raise ValueError(f"Unavailable CUDA device: {device}")
    return str(value)

def _cuda_index_from_device(device):
    return torch.device(_normalize_device(device)).index
