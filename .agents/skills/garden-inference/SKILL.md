---
name: garden-inference
description: Inspect, configure or run this GARDEN checkout's RGB-to-scene inference, manual box annotation and MuJoCo/Viser viewing. Does not cover training or benchmark evaluation.
---

The public entry is `python -B -m garden`; use its `--help` and the README for arguments. `garden/config.py` owns path resolution and input validation; paths resolve against the config file. `garden/defaults.py` owns stage order and research defaults. `garden/pipeline.py` runs images → reconstruction → objects → poses → disentanglement → export. `garden/runtime/` owns each model boundary; `garden/runtime/scaling.py` owns scale dispatch and post-DP policy.

Before an authorized inference run, resolve the actual config with `preflight --config ...`, then `preflight --config ... --runtime` in the intended CUDA environment. Do not guess an alternative weight layout or silently download replacement models. Read `docs/environment.md` for native build and offline DINOv2 cache setup. FoundationPose registration consumes the full scaled SAM 3D Objects mesh in OpenCV coordinates. Runtime preflight does not establish model compatibility; a real run supplies that evidence.

Weights may use the author's `inputs/checkpoints/` layout and stay outside Git. Outputs/cache/build products must remain outside source trees. Each run requires a fresh output directory; failed output is diagnostic evidence, not a successful or resumable result.

`manifest.json` is the run-state authority. Its `COMPLETE` covers reconstruction/export only. Use `view` for interactive simulation and its separate external output directory. Do not reinterpret viewer renders as paper metrics. GV uses +Y gravity; preserve the successful-path pose, scale and DP conventions when debugging.

Run CPU checks with `python -B -m unittest discover -s tests -v`. They cover entry/config/manifest, geometry and orchestration with model test doubles; they do not validate CUDA inference. For model failures, freeze the nearest saved upstream artifact (`reconstruction.pt`, `pipeline_results.pt`, object SAM3D/pose outputs) and inspect the owning stage before rerunning expensive producers. Current validation/release limitations are in the README; source provenance and third-party terms are in `provenance.json` and `THIRD_PARTY.md`.
