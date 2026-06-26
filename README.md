# GARDEN Project Page

Static project page for:

`GARDEN: Gravity-Aligned Reconstruction of Disentangled ENvironments from RGB images` (ECCV 2026)

## Entry

Open `index.html` directly in a browser, or serve the folder:

```bash
python3 -m http.server 8000
# then open http://<host>:8000/
```

## Layout

The page is fully self-contained (all media live in `assets/`) and includes:

1. Hero with title, authors (Zhejiang University & Ant Group), and ECCV 2026 venue;
2. TL;DR + teaser figure;
3. Abstract;
4. Method: pipeline overview plus the four stages (Gravity-View alignment, target-driven object
   factorization, point-conditional background disentanglement, unified physics simulation);
5. Overview video (compressed supplementary video, < 20 MB);
6. Results: qualitative comparisons + quantitative tables
   (object-centric, holistic scene, gravity estimation, NVS ablation, efficiency);
7. BibTeX citation (click "Citation" in the hero to copy).

## Assets

- `teaser.png`, `pipeline.png`, `method.png`, `gv_motivation.png`, `sim_compare.png`, `qualitative.png`
  — rendered from `ECCV2026_GARDEN_CR/fig/*.pdf`.
- `supplementary_video.mp4` — `GARDEN_Supplementary_Video.mp4` re-encoded to 1080p H.264 (~17 MB).
- `video_poster.jpg` — poster frame for the overview video.

## Content source

Distilled from `ECCV2026_GARDEN_CR/`:

- `main.tex`, `content/abstract.tex`, `content/introduction.tex`, `content/method.tex`,
  `content/experiments.tex`, `content/conclusion.tex`, and the result tables in `content/experiments.tex`.

## Recommended next updates

1. Add the final arXiv and code links (currently marked *Coming Soon*).
2. Add author homepages for Jiahao Sun, Hongyu Zhou, and Liang Li.
3. Replace the draft BibTeX with the final camera-ready citation if metadata changes.
