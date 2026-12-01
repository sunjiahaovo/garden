"""The single inference orchestrator. Model implementations live in runtime/."""
import gc
from pathlib import Path
import random

from .defaults import DEFAULT_GS_OPACITY_SCALE, FP_ITERATIONS, OBJECT_Y_OFFSET
from .environment import activate, check_runtime
from .manifest import Run


def infer(plan):
    activate(plan.cache_dir)
    check_runtime(plan)
    from .runtime.sam3d_utils import resolve_sam3d_config
    resolve_sam3d_config(plan.weights["sam3d"], plan.devices["sam3d"])
    import numpy as np
    import torch
    from .runtime.io_utils import load_images, validate_image_boxes
    from .runtime.weights import load_da3
    from .runtime.da3_utils import run_da3_inference_multi
    from .runtime.sam3_utils import setup_sam3
    from .runtime.sam3d_utils import Sam3dInferenceWrapper
    from .runtime.objects import reconstruct_object
    from .runtime.scene import _run_foundation_pose_for_objects, _auto_delete_and_save
    from .runtime.scaling import SCALES
    from .simulation import prepare_simulation_files

    random.seed(plan.seed)
    np.random.seed(plan.seed)
    torch.manual_seed(plan.seed)
    torch.cuda.manual_seed_all(plan.seed)
    run = Run(plan)
    with run.stage("images") as state:
        images = load_images(plan.images)
        validate_image_boxes(images, plan.objects)
        state["count"] = len(images)
        state["shape"] = list(images[0].shape)
    with run.stage("reconstruction"):
        model = load_da3(plan.weights["da3"], plan.weights["gv"], plan.devices["da3"])
        values = run_da3_inference_multi(model, images)
        names = ("da3_pointmaps_local", "da3_depths", "da3_depth_confs", "da3_intrinsics", "da3_camera_poses", "da3_points_world", "da3_points_gv", "da3_gv_camera_poses", "da3_R_c02gv", "da3_gs_world")
        def cpu(value):
            if isinstance(value, dict):
                return {k: cpu(v) for k, v in value.items()}
            return value.detach().cpu() if torch.is_tensor(value) else value
        reconstruction = dict(zip(names, map(cpu, values)))
        for name in names[:-1]:
            value = reconstruction[name]
            if value is None or not torch.isfinite(value).all():
                raise ValueError(f"DA3/GV produced invalid {name}")
        if not reconstruction["da3_gs_world"] or any(not torch.isfinite(value).all() for value in reconstruction["da3_gs_world"].values()):
            raise ValueError("DA3 did not produce Gaussian splats")
        reconstruction.update(images=torch.from_numpy(np.stack(images)), image_paths=plan.images, selected_index=0)
        torch.save(reconstruction, run.root / "reconstruction.pt")
        del model, values
        gc.collect()
        torch.cuda.empty_cache()
    with run.stage("objects") as state:
        sam3 = setup_sam3(plan.weights["sam3"], plan.weights["sam3_bpe"], plan.devices["sam3"])
        sam3d = Sam3dInferenceWrapper(plan.weights["sam3d"], device=plan.devices["sam3d"])
        objects = []
        state["completed_object_ids"] = []
        for obj in plan.objects:
            state["current_object_id"] = obj["object_id"]
            run.save()
            objects.append(reconstruct_object(obj, images, plan.images, reconstruction, plan.output_dir, plan.seed, plan.devices, sam3, sam3d, plan.scale_strategy))
            state["completed_object_ids"].append(obj["object_id"])
        reconstruction["objects"] = objects
        torch.save(reconstruction, run.root / "pipeline_results.pt")
        del sam3, sam3d
        gc.collect()
        torch.cuda.empty_cache()
    with run.stage("poses"):
        _run_foundation_pose_for_objects(plan.output_dir, FP_ITERATIONS, plan.devices["foundationpose"], plan.weights["foundationpose"])
        gc.collect()
        torch.cuda.empty_cache()
    with run.stage("disentanglement"):
        scene_path = _auto_delete_and_save(plan.output_dir, plan.weights["dp"], plan.devices["dp"], save_scene=True, gs_opacity_scale=DEFAULT_GS_OPACITY_SCALE, use_da3_conf_filter=True, enable_scale_optimization=SCALES[plan.scale_strategy].optimize_after_dp)
    with run.stage("export"):
        scene = torch.load(scene_path, map_location="cpu", weights_only=False)
        if len(scene["object_meshes"]) != len(plan.objects) or not scene["floor_meshes"]:
            raise ValueError("Scene export lacks planned objects or a floor mesh")
        points = scene["point_cloud"]["points"]
        if not len(points) or not np.isfinite(points).all():
            raise ValueError("Scene background is empty or nonfinite")
        for mesh in scene["object_meshes"] + scene["floor_meshes"]:
            if not len(mesh["vertices"]) or not len(mesh["faces"]) or not np.isfinite(mesh["vertices"]).all():
                raise ValueError("Scene contains an empty or nonfinite mesh")
        xml_path, _, _ = prepare_simulation_files(scene, run.root / "physics_sim", object_z_offset=OBJECT_Y_OFFSET)
        run.finish({"scene": scene_path, "simulation_xml": xml_path, "reconstruction": run.root / "pipeline_results.pt"}, completing_stage="export")
    return Path(scene_path)

