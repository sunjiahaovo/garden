import argparse
import json
import logging
from pathlib import Path

from .config import resolve, external_path


def preflight(args):
    plan = resolve(args.config)
    report = {"level": "paths-and-schema", "plan": plan.to_dict()}
    if args.runtime:
        from .environment import activate, check_runtime
        activate(plan.cache_dir)
        check_runtime(plan)
        from .runtime.sam3d_utils import resolve_sam3d_config
        resolve_sam3d_config(plan.weights["sam3d"], plan.devices["sam3d"])
        report["level"] = "runtime-dependencies-and-assets"
    print(json.dumps(report, indent=2))


def infer(args):
    from .pipeline import infer as run
    print(run(resolve(args.config)))


def annotate(args):
    from .environment import activate
    activate(args.cache_dir)
    from .annotation import launch
    launch(args.images, args.output, args.port)


def view(args):
    from .environment import activate
    activate(args.cache_dir)
    from .simulation import load_scene_data, prepare_simulation_files, run_simulation
    from .defaults import OBJECT_Y_OFFSET
    output = external_path(args.output_dir, "output_dir")
    if output.exists():
        raise ValueError(f"Viewer output directory already exists: {output}")
    import math
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        raise ValueError("Simulation duration must be finite and positive")
    scene = load_scene_data(str(Path(args.scene).resolve()))
    # Viewing a scene writes new render artifacts under this invocation's output.
    render = scene.get("scene_render", {})
    render.update(root_dir=str(output / "render"), rendered_dir=str(output / "render/rendered"), compare_dir=str(output / "render/compare"))
    scene["scene_render"] = render
    xml, objects, floor = prepare_simulation_files(scene, output, object_z_offset=OBJECT_Y_OFFSET)
    run_simulation(scene, xml, objects, floor, output, sim_time=args.seconds, port=args.port)


COMMANDS = {"preflight": preflight, "infer": infer, "annotate": annotate, "view": view}


def main(argv=None):
    parser = argparse.ArgumentParser(description="GARDEN: inference from multi-view RGB images")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("preflight", "infer"):
        child = sub.add_parser(command)
        child.add_argument("--config", required=True, help="JSON configuration; paths are relative to this file")
        if command == "preflight":
            child.add_argument("--runtime", action="store_true", help="Also check CUDA dependencies and SAM3D asset references")
    child = sub.add_parser("annotate", help="Create bounding boxes on the inference-preprocessed images")
    child.add_argument("--images", required=True)
    child.add_argument("--output", required=True, help="New objects JSON outside the source tree")
    child.add_argument("--cache-dir", required=True)
    child.add_argument("--port", type=int, default=8084)
    child = sub.add_parser("view", help="View the reconstructed scene and run interactive MuJoCo simulation")
    child.add_argument("--scene", required=True)
    child.add_argument("--output-dir", required=True)
    child.add_argument("--cache-dir", required=True)
    child.add_argument("--seconds", type=float, default=10.0)
    child.add_argument("--port", type=int, default=8083)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        COMMANDS[args.command](args)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        parser.exit(1, f"GARDEN: {error}\n")


if __name__ == "__main__":
    main()

