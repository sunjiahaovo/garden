# Source attribution and redistribution status

This checkout was prepared from the local research repository `VGGTPL`, commit `996531f7b3d151c0b774e42b5e364e7a4c573c07` (`origin/master`). Its source-to-destination mapping is in [provenance.json](provenance.json). That commit identifies the research snapshot; it does not establish the original upstream commit of every vendored component.

| Component | Location | License information |
| --- | --- | --- |
| Original GARDEN code, including GV/DP integration | `garden/` | [Apache License 2.0](LICENSE) |
| Depth Anything 3 | `garden/models/da3/` | [Upstream Apache-2.0 license](garden/models/da3/LICENSE) and per-file notices |
| Pi3 / DINO-derived decoder layers | `garden/models/pi3/` | [Pi3 license](garden/models/pi3/LICENSE) and original per-file notices. Nested dependencies retain their own terms. |
| SAM3 | `third_party/sam3/` | [Meta SAM License for SAM3](third_party/sam3/LICENSE) |
| SAM 3D Objects | `third_party/sam3d_objects/` | [Meta SAM License for SAM 3D Objects](third_party/sam3d_objects/LICENSE) |
| FoundationPose | `third_party/FoundationPose/` | Original [LICENSE](third_party/FoundationPose/LICENSE) retained, along with NVIDIA notices |
| Grid encoder | `third_party/FoundationPose/bundlesdf/mycuda/torch_ngp_grid_encoder/` | Original [LICENSE](third_party/FoundationPose/bundlesdf/mycuda/torch_ngp_grid_encoder/LICENSE) retained |

The license texts for Depth Anything 3, Pi3, SAM3 and SAM 3D Objects come from their respective upstream repositories. Exact upstream revisions and nested dependency terms still need review. The root license applies to original GARDEN code. Model weights are distributed separately under their owners' terms.

Local adaptations include explicit checkpoint paths, external cache/output locations, FoundationPose extension imports, removal of notebook-only helpers, and inference checkpoint loading without Lightning. SAM3's image builder retains a small import closure that includes data/transforms under upstream `train/`; FoundationPose's predictors reside under upstream `learning/training/`. Those directory names are retained for imports, but no GARDEN training entry or benchmark runner is exported.
