import numpy as np
import torch
from PIL import Image

from .device_utils import _normalize_device, _cuda_index_from_device


from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def setup_sam3(checkpoint_path, bpe_path, device="cuda"):
    """
    Setup SAM3 Model.

    Args:
        device: Device to use

    Note: enable_inst_interactivity is disabled because SAM3InteractiveImagePredictor
    requires a separate backbone that significantly increases memory usage.
    We use the grounding mode with improved parameters instead.
    """
    device = _normalize_device(device)
    cuda_idx = _cuda_index_from_device(device)
    if cuda_idx is not None:
        torch.cuda.set_device(cuda_idx)
    SAM3_BPE_PATH = bpe_path
    SAM3_CKPT_PATH = checkpoint_path

    if cuda_idx is not None:
        with torch.cuda.device(cuda_idx):
            model = build_sam3_image_model(
                bpe_path=SAM3_BPE_PATH,
                checkpoint_path=SAM3_CKPT_PATH,
                device=device,
                eval_mode=True,
                load_from_HF=False,
                enable_inst_interactivity=False,
            )
    else:
        model = build_sam3_image_model(
            bpe_path=SAM3_BPE_PATH,
            checkpoint_path=SAM3_CKPT_PATH,
            device=device,
            eval_mode=True,
            load_from_HF=False,
            enable_inst_interactivity=False,
        )
    model = model.to(torch.device(device))
    # Use lower confidence threshold to get more mask candidates
    processor = Sam3Processor(model, device=device, confidence_threshold=0.05)
    processor.device = torch.device(device)
    return processor


def get_sam3_mask(processor, image_np, box_cxcywh_norm=None, bbox_xyxy=None):
    """
    Get mask from SAM3 using grounding mode (add_geometric_prompt).

    Args:
        processor: Sam3Processor instance
        image_np: RGB image as numpy array (H, W, 3)
        box_cxcywh_norm: Box in [cx, cy, w, h] normalized format, or None
        bbox_xyxy: Box in [x1, y1, x2, y2] pixel format (used for IoU-based selection)

    Returns:
        mask: Boolean mask (H, W)
    """
    H, W = image_np.shape[:2]
    image_pil = Image.fromarray(image_np)
    state = processor.set_image(image_pil)

    if box_cxcywh_norm is None:
        # Full image center
        box_cxcywh_norm = [0.5, 0.5, 1.0, 1.0]

    box_cxcywh_norm = torch.as_tensor(box_cxcywh_norm, dtype=torch.float32, device=processor.device)

    state = processor.add_geometric_prompt(box=box_cxcywh_norm, label=True, state=state)

    masks = state.get("masks")
    scores = state.get("scores")

    if masks is None or masks.shape[0] == 0:
        return np.zeros((H, W), dtype=bool)

    # masks: (N, 1, H, W), scores: (N,)
    masks_np = masks.detach().cpu().numpy()[:, 0]  # (N, H, W)
    scores_np = scores.detach().cpu().numpy() if scores is not None else None

    # If bbox_xyxy is provided, select mask with best IoU overlap
    if bbox_xyxy is not None and masks_np.shape[0] > 1:
        x1, y1, x2, y2 = map(int, bbox_xyxy)
        x1, x2 = max(0, x1), min(W, x2)
        y1, y2 = max(0, y1), min(H, y2)

        # Create bbox mask
        bbox_mask = np.zeros((H, W), dtype=bool)
        bbox_mask[y1:y2, x1:x2] = True

        best_idx = 0
        best_score = -1

        for i in range(masks_np.shape[0]):
            mask_i = masks_np[i] > 0.5
            intersection = (mask_i & bbox_mask).sum()
            union = (mask_i | bbox_mask).sum()
            iou = intersection / max(union, 1)

            # Prefer masks that are mostly inside the bbox
            coverage = intersection / max(mask_i.sum(), 1)

            # Combined score: IoU + coverage + model confidence
            conf = scores_np[i] if scores_np is not None else 0.5
            combined = 0.4 * iou + 0.4 * coverage + 0.2 * conf

            if combined > best_score:
                best_score = combined
                best_idx = i

        return masks_np[best_idx].astype(bool)

    # Default: return first mask (highest confidence)
    return masks_np[0].astype(bool)


def xyxy_to_cxcywh_norm(x1: float, y1: float, x2: float, y2: float, w: int, h: int):
    x1 = float(np.clip(x1, 0, w - 1))
    x2 = float(np.clip(x2, 0, w - 1))
    y1 = float(np.clip(y1, 0, h - 1))
    y2 = float(np.clip(y2, 0, h - 1))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return [cx / w, cy / h, bw / w, bh / h]


