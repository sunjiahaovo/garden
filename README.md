<h1 align="center">GARDEN</h1>
<p align="center"><strong>Gravity-Aligned Reconstruction of Disentangled ENvironments from RGB images</strong></p>
<p align="center">Jiahao Sun · Dingkun Wei · Zehong Shen · Hongyu Zhou · Yujun Shen · Liang Li</p>
<p align="center"><strong>ECCV 2026</strong></p>
<p align="center"><a href="https://sunjiahaovo.github.io/garden/">Project Page & Videos</a> · <a href="https://arxiv.org/abs/2606.03921">Paper</a> · <a href="https://huggingface.co/sunjiahaovo/GARDEN">Model Weights</a> · <a href="#quick-start">Quick Start</a> · <a href="#citation">Citation</a></p>

## Overview

GARDEN turns multi-view RGB images of a static scene into a gravity-aligned 3D environment. Draw a box around each object you want to interact with. GARDEN reconstructs those objects as rigid meshes, places them in the scene, and removes their points from the background. You can then move the objects in MuJoCo while viewing the reconstructed scene in Viser.

![GARDEN pipeline from RGB views to a gravity-aligned scene with individual rigid objects](https://sunjiahaovo.github.io/garden/assets/pipeline.png)

This repository contains the official inference code for our ECCV 2026 paper.

## Release Checklist

- [x] [Inference code](#quick-start)
- [x] [Gravity-View predictor weights for DA3](https://huggingface.co/sunjiahaovo/GARDEN/tree/main/da3)
- [x] [Conditional 3D point classification network weights](https://huggingface.co/sunjiahaovo/GARDEN/tree/main/dp)
- [ ] Gravity-View predictor weights for Pi3
- [ ] Training code
- [ ] Training data

## Installation

Clone the repository and run the commands below from its root.

```bash
git clone https://github.com/sunjiahaovo/garden.git
cd garden
```

Use Linux with an NVIDIA GPU. Set up CUDA PyTorch, the DA3 image processor, and the SAM 3D Objects and FoundationPose dependencies using the [environment guide](docs/environment.md). Install the Python requirements in that environment, then build the two FoundationPose extensions.

```bash
python -m pip install -r requirements.txt
python -B tools/build_foundationpose.py --build-dir ../GARDEN-build/foundationpose
```

Add the extension directory printed by the build command to `PYTHONPATH`. The environment guide lists the native dependencies and the SAM 3D Objects DINO cache requirement.

### Checkpoints

From the repository root, download the two GARDEN checkpoints with the Hugging Face CLI. The command places the gravity-rotation checkpoint under `da3/` and the point classifier under `dp/`. [Browse GARDEN weights](https://huggingface.co/sunjiahaovo/GARDEN/tree/main)

```bash
hf download sunjiahaovo/GARDEN --include "*.ckpt" --local-dir inputs/checkpoints
```

Download the following upstream assets as well. All destinations in the table are relative to `inputs/checkpoints/`. Request access on both Meta model pages and run `hf auth login` with the approved account before downloading their weights.

| Component | Files to download and where to put them | Official source |
| --- | --- | --- |
| Depth Anything 3 | Save `model.safetensors` from **DA3-GIANT-1.1** as `da3/da3_giant.safetensors`. GARDEN loads it together with `da3/R_c02gv.ckpt`. | [DA3-GIANT-1.1 checkpoint](https://huggingface.co/depth-anything/DA3-GIANT-1.1/blob/main/model.safetensors) |
| SAM3 | Download `sam3.pt` and the compressed BPE vocabulary into `sam3/`. Keep both filenames as distributed. | [SAM3 weights and access request](https://huggingface.co/facebook/sam3) · [BPE vocabulary](https://raw.githubusercontent.com/facebookresearch/sam3/main/sam3/assets/bpe_simple_vocab_16e6.txt.gz) |
| SAM 3D Objects | Copy the **contents** of the upstream `checkpoints/` directory into `sam3d/`. The resulting entry point is `sam3d/pipeline.yaml`. | [Model and access request](https://huggingface.co/facebook/sam-3d-objects) · [Checkpoint directory](https://huggingface.co/facebook/sam-3d-objects/tree/main/checkpoints) |
| FoundationPose | Place both dated directories under `foundationpose/`. The scorer uses `2024-01-11-20-02-45` and the refiner uses `2023-10-28-18-33-37`. Each needs `config.yml` and `model_best.pth`. | [Official weight download folder](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i?usp=sharing) |

```text
inputs/checkpoints/
├── da3/
│   ├── da3_giant.safetensors
│   └── R_c02gv.ckpt
├── dp/
│   └── dp_scannet-lr_5e-4_scannet_full_augs_0203_e099-s002000.ckpt
├── sam3/
│   ├── sam3.pt
│   └── bpe_simple_vocab_16e6.txt.gz
├── sam3d/
│   ├── pipeline.yaml
│   └── ...                         # configs and weights referenced by the YAML
└── foundationpose/
    ├── 2024-01-11-20-02-45/        # config.yml and model_best.pth
    └── 2023-10-28-18-33-37/        # config.yml and model_best.pth
```

SAM 3D Objects also loads its DINOv2 image conditioner through Torch Hub. For offline use, put the DINOv2 source tree (including `hubconf.py`) under `<cache_dir>/torch/hub/facebookresearch_dinov2_main/` and the [ViT-L/14 register weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth) under `<cache_dir>/torch/hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth`. [Official DINOv2 code and pretrained weights](https://github.com/facebookresearch/dinov2#pretrained-models)

## Quick Start

### 1. Run a bundled example

After [installation](#installation) and [checkpoint setup](#checkpoints), start with `dining_room`, the smallest example. Each scene includes the RGB views used by the pipeline and one saved bounding box per object. The bundled configs place DA3 and SAM3 on `cuda:0`, and SAM 3D Objects, FoundationPose and DP on `cuda:1`. Adjust `devices` for your hardware. The commands below run reconstruction and open the result in the interactive viewer.

| Example inputs | RGB views | Objects |
| --- | ---: | ---: |
| [dining_room](examples/dining_room) | 11 | 4 |
| [bicycle](examples/bicycle) | 49 | 2 |
| [table](examples/table) | 14 | 5 |

```bash
SCENE=dining_room
python -B -m garden preflight --config "configs/${SCENE}.json" --runtime
python -B -m garden infer --config "configs/${SCENE}.json"
python -B -m garden view \
  --scene "../GARDEN-output/${SCENE}/scene_data_auto.pt" \
  --output-dir "../GARDEN-output/${SCENE}-view" \
  --cache-dir ../GARDEN-cache
```

Open the Viser URL printed by the last command and press **Start** to simulate. To try another scene, set `SCENE=bicycle` or `SCENE=table` and run the same commands. For a repeat run, choose a fresh `output_dir` in the scene config and update both viewer paths accordingly.

### 2. Run on your own images

#### Select objects

Put your RGB views in `../GARDEN-data/images/`. Start the annotation tool and open the Gradio URL it prints.

```bash
python -B -m garden annotate \
  --images ../GARDEN-data/images \
  --output ../GARDEN-data/objects.json \
  --cache-dir ../GARDEN-cache
```

Select each object once in the view where it is clearest. Click two opposite corners of its box, add the object, and save. To supply existing annotations, follow the [JSON example](configs/objects.example.json). Frame indices start at zero in natural filename order. Boxes use pixel coordinates in the DA3-preprocessed image shown in the annotator. Supply at least one object and give each a unique nonnegative integer ID.

#### Reconstruct the scene

The [example configuration](configs/inference.example.json) uses the image, annotation and checkpoint paths above and assigns all models to `cuda:0`. Copy it and adjust paths or device assignments for your machine. Relative paths resolve from the configuration file's directory. Choose a fresh output directory for each run and keep outputs and caches outside the checkout.

```bash
cp configs/inference.example.json configs/local.json
python -B -m garden preflight --config configs/local.json
python -B -m garden preflight --config configs/local.json --runtime
python -B -m garden infer --config configs/local.json
```

GARDEN aligns the DA3 reconstruction to gravity, generates SAM3 masks and SAM 3D Objects meshes, estimates poses with FoundationPose, and removes duplicate object geometry with its point classifier. With the example paths, the exported scene is in `../GARDEN-output/scene-001/`.

| Output | Contents |
| --- | --- |
| `scene_data_auto.pt` | Disentangled background, object meshes, floor and Gaussian splats for the viewer |
| `physics_sim/scene.xml` | MuJoCo scene with the floor and object collision meshes |
| `obj_000/` | Per-object masks, meshes and pose estimates |
| `manifest.json` | Resolved inputs and status of each stage. A completed export is marked `COMPLETE`. |

#### View and simulate

```bash
python -B -m garden view \
  --scene ../GARDEN-output/scene-001/scene_data_auto.pt \
  --output-dir ../GARDEN-output/scene-001-view \
  --cache-dir ../GARDEN-cache
```

Open the Viser URL and press **Start** to simulate. Pause, reset or scrub through the motion with the progress slider. Each object collides only with the estimated floor under gravity along **+Y**. Objects can pass through one another. The background point cloud and Gaussian splats provide the visual context.

## Citation

```bibtex
@inproceedings{sun2026garden,
  title     = {{GARDEN}: Gravity-Aligned Reconstruction of Disentangled {ENvironments} from {RGB} images},
  author    = {Sun, Jiahao and Wei, Dingkun and Shen, Zehong and Zhou, Hongyu and Shen, Yujun and Li, Liang},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```

## Acknowledgements and licenses

Original GARDEN code is licensed under [Apache License 2.0](LICENSE). GARDEN builds on Depth Anything 3, Pi3, DINO, SAM3, SAM 3D Objects and FoundationPose. Bundled upstream code retains its own terms, including FoundationPose's non-commercial use restriction. Model weights have separate terms. See the [third-party notices](THIRD_PARTY.md) and [source mapping](provenance.json).
