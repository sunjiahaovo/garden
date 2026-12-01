"""Image preprocessing shared by annotation and inference."""
import os
import numpy as np
import torch
from PIL import Image, ImageOps
import cv2
from garden.defaults import PROCESS_RES, PROCESS_METHOD


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def load_images(paths):
    from depth_anything_3.utils.io.input_processor import InputProcessor
    processor = InputProcessor()
    images = []
    for path in paths:
        with Image.open(path) as raw:
            rgb = ImageOps.exif_transpose(raw).convert("RGB")
        tensor, _, _, _ = processor._process_one(rgb, extrinsic=None, intrinsic=None, process_res=PROCESS_RES, process_res_method=PROCESS_METHOD)
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor.dtype).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=tensor.dtype).view(3, 1, 1)
        image = ((tensor * std + mean).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        if images and image.shape != images[0].shape:
            image = cv2.resize(image, (images[0].shape[1], images[0].shape[0]))
        images.append(image)
    return images


def validate_image_boxes(images, objects):
    for obj in objects:
        image = images[obj["selected_index"]]
        if obj["bbox_xyxy"][2] > image.shape[1] or obj["bbox_xyxy"][3] > image.shape[0]:
            raise ValueError(f"Object {obj['object_id']}: bbox exceeds preprocessed image size {image.shape[1]} x {image.shape[0]}")

