"""SAM3 masks and SAM3D mesh generation from the selected DA3 view."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import cv2
import trimesh
from pytorch3d.transforms import Transform3d
from sam3d_objects.pipeline.inference_pipeline_pointmap import camera_to_pytorch3d_camera
from .sam3_utils import xyxy_to_cxcywh_norm, get_sam3_mask
from .scaling import SCALES


def reconstruct_object(obj, images, paths, reconstruction, output_dir, seed, devices, sam3, sam3d, scale_strategy):
    object_id, index = obj["object_id"], obj["selected_index"]
    image = images[index]
    height, width = image.shape[:2]
    directory = Path(output_dir) / f"obj_{object_id:03d}"
    directory.mkdir()
    bbox = obj["bbox_xyxy"]
    preview = image.copy()
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
    Image.fromarray(preview).save(directory / "sam3_bbox_debug.png")
    with torch.cuda.device(devices["sam3"]):
        mask = get_sam3_mask(sam3, image, box_cxcywh_norm=xyxy_to_cxcywh_norm(*bbox, width, height), bbox_xyxy=bbox)
    if mask.shape != (height, width) or not mask.any():
        raise ValueError(f"Object {object_id}: SAM3 produced an empty or invalid mask")
    Image.fromarray((mask * 255).astype(np.uint8)).save(directory / "sam3_mask_debug.png")
    points = reconstruction["da3_pointmaps_local"][0, index].to(devices["sam3d"])
    transform = Transform3d().rotate(camera_to_pytorch3d_camera(device=points.device).rotation).to(points.device)
    pointmap = transform.transform_points(points.reshape(-1, 3)).reshape(height, width, 3).contiguous()
    pointmap[~torch.from_numpy(mask.astype(bool)).to(points.device)] = float("nan")
    intrinsics = reconstruction["da3_intrinsics"][0, index]
    with torch.cuda.device(devices["sam3d"]):
        outputs = sam3d(image, mask, seed=seed, pointmap=pointmap, intrinsic=intrinsics.to(devices["sam3d"]))
    if not outputs.get("mesh"):
        raise ValueError(f"Object {object_id}: SAM3D returned no mesh")
    old_scale = outputs.get("scale")
    if old_scale is not None:
        outputs["sam3d_pred_scale_raw"] = old_scale.detach().cpu() if torch.is_tensor(old_scale) else old_scale
    SCALES[scale_strategy].apply(outputs, mask, reconstruction["da3_depths"][0, index].numpy(), intrinsics.numpy())
    outputs["scale_source"] = scale_strategy
    glb = outputs.get("glb")
    if glb is None:
        raise ValueError(f"Object {object_id}: SAM3D returned no decoded GLB")
    glb_path, ply_path = directory / "sam3d_output.glb", directory / "sam3d_output.ply"
    glb.export(glb_path)
    mesh = glb
    if isinstance(glb, trimesh.Scene):
        meshes = [g for g in glb.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"Object {object_id}: GLB contains no mesh")
        mesh = trimesh.util.concatenate(meshes)
    mesh.export(ply_path)
    result_path = directory / "sam3d_output.pt"
    torch.save(outputs, result_path)
    return dict(obj, sam3_mask=torch.from_numpy(mask), sam3d_output_path=str(result_path), sam3d_output_keys=list(outputs), mesh_glb_path=str(glb_path), mesh_ply_path=str(ply_path), object_dir=str(directory), selected_image_path=paths[index])
