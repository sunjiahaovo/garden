# Inference environment

An example Linux environment uses Python 3.10, PyTorch 2.5.1+cu124 and the CUDA toolkit. `requirements.txt` lists Python dependencies and the table below covers separately installed components.

## Runtime components

| Component | Source used by GARDEN | Additional environment requirement |
| --- | --- | --- |
| DA3 + GV | `garden/models/da3`, selected Pi3 decoder layers | CUDA PyTorch/torchvision, einops, e3nn, safetensors |
| DA3 input processing | Installed `depth_anything_3.utils.io.input_processor.InputProcessor` | [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3); `_process_one` API matching this code |
| SAM3 | `third_party/sam3` | SAM3 native/runtime dependencies, tokenizer BPE and checkpoint |
| SAM3D | `third_party/sam3d_objects` | [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) environment including PyTorch3D, sparse convolutions, rendering extensions and `utils3d` |
| FoundationPose | `third_party/FoundationPose` | nvdiffrast, PyTorch3D, Warp, Open3D, `mycpp` and `common` extensions |
| Simulation / UI | `garden/simulation.py`, `garden/annotation.py` | MuJoCo, Viser and Gradio |

Use matching PyTorch, torchvision, CUDA toolkit and compiler versions when building extensions. SAM3D imports sparse and renderer modules dynamically; depending on its configuration, it requires spconv, xformers/flash-attn, diff-gaussian-rasterization, diffoctreerast and vox2seq. These CUDA packages are deliberately not replaced by similarly named unverified PyPI packages. Follow their upstream installation instructions in the GPU environment, then run GARDEN's runtime preflight.

Install the spconv build for your CUDA stack (for example, `spconv-cu124` for CUDA 12.4). GARDEN supplies DA3 intrinsics directly to SAM 3D Objects. Its optional intrinsics estimation path requires [MoGe](https://github.com/microsoft/MoGe). FlexiCubes validates tensor shapes with PyTorch.

Use an isolated Python environment. Adding an entire system environment through a `.pth` file can also expose optional packages. Older versions of wandb imported by timm can require NumPy 1.x.

This source snapshot includes the `spconv` sparse convolution backend. It does not include `conv_torchsparse`; do not set `SPARSE_BACKEND=torchsparse`. The optional upstream `mesh_renderer` is also absent; the GARDEN path uses PyTorch3D layout rendering with texture baking and mesh postprocessing disabled, as in the research demo.

GARDEN activates its bundled SAM3/SAM3D/ FoundationPose namespaces before importing models. Do not preload another installation of these packages into the same Python process. Bundled namespaces preserve checkpoint pickle identities and the research version's pointmap/intrinsic modifications.

## FoundationPose extensions

`mycpp` is a pybind11 C++ module; `common` is the CUDA extension used by FoundationPose. Build products belong outside this checkout. Install CMake, Boost system and program_options, Eigen, pybind11 and the CUDA toolkit. If a container predefines `TORCH_CUDA_ARCH_LIST` for newer architectures than your PyTorch supports, set it for the target GPU **before building nvdiffrast, PyTorch3D or FoundationPose**. For an RTX 4090, set the architecture before compiling.

```bash
export TORCH_CUDA_ARCH_LIST=8.9
```

Build FoundationPose with the Python interpreter from your inference environment:

```bash
python -B tools/build_foundationpose.py --build-dir ../GARDEN-build/foundationpose
```

The script prints the exact Python extension directory. Add that directory to `PYTHONPATH` in the environment used for GARDEN. It does not install packages, modify an existing Python environment, or download sources. You can rerun the command in the same external build directory after fixing a dependency. Use a separate build directory when changing the Python or compiler toolchain.

## Assets and caches

`weights.sam3d` points to the upstream `pipeline.yaml`. GARDEN resolves its referenced model configurations and checkpoints against the YAML's directory and checks those paths before inference. Keep the relative paths inside the bundle intact. The DINO conditioner uses Torch Hub for its source code and pretrained weights. See the [checkpoint sources and cache instructions](../README.md#checkpoints).

## Pose search on dense meshes

FoundationPose registers the full SAM 3D Objects mesh. Denser meshes require more GPU memory during pose search.

The launcher directs Hugging Face, Torch Hub, CUDA, Triton, Gradio and temporary caches into `cache_dir`. Hugging Face/Transformers offline mode prevents an unnoticed Hub model substitution. With both DINOv2 cache entries present, the conditioner loads the repository locally and reuses its cached weights across instances. Runtime preflight checks installed dependencies and direct asset references; only a real inference run validates dynamic Hydra targets, model compatibility and VRAM requirements.

The preflight and inference commands use the same resolver. Fix the reported environment or asset owner rather than changing model names, thresholds or randomizing missing weights.
