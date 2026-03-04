# Triplet Dataset Pipeline

<p align="center">
  Dataset generation pipeline for
  <a href="https://arxiv.org/abs/2511.12675"><b>Appreciate the View: A Task-Aware Evaluation Framework for Novel View Synthesis</b></a>
  <br>
  <em>Saar Stern, Ido Sobol, Or Litany — 3DV 2026</em>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2511.12675">
    <img src="https://img.shields.io/badge/arXiv-2511.12675-b31b1b.svg">
  </a>
  <a href="https://saarst.github.io/appreciate-the-view-website/">
    <img src="https://img.shields.io/badge/Project-Page-green.svg">
  </a>
  <a href="LICENSE_NOTE.md">
    <img src="https://img.shields.io/badge/License-see_LICENSE__NOTE-blue.svg">
  </a>
</p>

This pipeline generates the valid/invalid triplet dataset used to train and
evaluate **PRISM** ($D_\text{PRISM}$ and $MMD_\text{PRISM}$).
Given a set of 3D objects from [Google Scanned Objects](https://app.gazebosim.org/GoogleResearch/fuel/collections/Google%20Scanned%20Objects),
it renders multi-view images, computes visibility masks via PyTorch3D, and
produces valid (positive) and invalid (negative) inpainted views using FLUX
ControlNet — all driven by a single JSON config.

## Pipeline Overview

| # | Stage | Tool | What it does |
|---|-------|------|--------------|
| 1 | `download` | Python | Download GSO model zips |
| 2 | `extract` | Python | Extract OBJ/MTL/textures |
| 3 | `render` | Blender 5 | Render $N$ azimuth views per object |
| 4 | `create_masks` | PyTorch3D | Visibility / invisibility / boundary masks |
| 5 | `process_masks` | OpenCV | Morphological cleanup |
| 6 | `mix_masks` | OpenCV | Combine masks with boundary regions |
| 7 | `caption` | BLIP | Auto-caption each object |
| 8 | `inpaint` | FLUX | ControlNet inpainting → positives & negatives |

## Setup

```bash
# Python environment (Python 3.12, PyTorch 2.5 + CUDA 12.1, PyTorch3D)
bash setup/install_pytorch3d_cu121_uv.sh
source .venv-viewmatch/bin/activate
python setup/validate_env.py

# Blender 5.0.1
bash setup/install_blender.sh
```

## Quick Start

Two datasets are provided:

| Dataset | Objects | Tasks | Purpose |
|---------|---------|-------|---------|
| `asics_smoke_test.json` | 1 | 4 | Quick sanity check |
| `viewmatch_train.json` | 40 | 9,600 | Full training set |

```bash
# Smoke test (< 3 min)
python run_pipeline.py --dataset datasets/asics_smoke_test.json --blender ~/blender-5.0.1-linux-x64/blender

# Full training set
python run_pipeline.py --dataset datasets/viewmatch_train.json --blender ~/blender-5.0.1-linux-x64/blender
```

Run specific stages:

```bash
python run_pipeline.py --dataset datasets/viewmatch_train.json --stages render,inpaint --blender ~/blender-5.0.1-linux-x64/blender
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | *(required)* | Path to dataset config JSON |
| `--stages` | `all` | Comma-separated stage names or `all` |
| `--blender` | `blender` | Blender binary path |
| `--artifacts_dir` | `artifacts/` | Intermediate files |
| `--output_dir` | `outputs/` | Final output root |

## Dataset Config

A single JSON file defines everything — objects, rendering params, mask params,
inpainting settings. Inpainting tasks are auto-generated from
`source_angles × angle_offsets × objects`.

<details>
<summary><b>Example</b> — <code>datasets/asics_smoke_test.json</code></summary>

```json
{
  "name": "asics_smoke_test",
  "source_dataset": "Google Scanned Objects",
  "objects": ["ASICS_GELAce_Pro_Pearl_WhitePink"],
  "render": {
    "num_views": 16,
    "elevation_deg": 30.0,
    "distance": 1.85,
    "lens": 35.0,
    "sensor_width": 32.0,
    "resolution": 576
  },
  "masks": {
    "resolution": 512,
    "dilation_kernel": 20,
    "close_kernel": 4,
    "open_kernel": 10
  },
  "inpaint": {
    "size": 768,
    "seeds": [45],
    "categories": ["positives", "negatives"],
    "source_angles": [0, 8],
    "angle_offsets": [2, 4],
    "strength": 0.85,
    "guidance_scale": 3.5,
    "true_guidance_scale": 1.0,
    "num_inference_steps": 8,
    "mask_percent_min": 0.05
  }
}
```

</details>

## Output

```
outputs/<dataset_name>/
├── dataset.json            # Config snapshot (provenance)
├── .checkpoint.json        # Stage tracker (enables resume)
├── positives/
│   ├── generation_log.json
│   └── <object>/           # Inpainted positive views
└── negatives/
    ├── generation_log.json
    └── <object>/           # Inpainted negative views
```

Completed stages are checkpointed — re-running resumes from where it left off.
Delete `.checkpoint.json` to force a full re-run.

## Notes

- **GPU required.** Tested with NVIDIA A40 + CUDA 12.1. If your setup differs, adjust `setup/install_pytorch3d_cu121_uv.sh` accordingly.
- Review upstream licenses before publishing generated assets or the dataset itself — see [LICENSE_NOTE.md](LICENSE_NOTE.md).

## Acknowledgements

The inpainting stage uses vendored code from
[FLUX-Controlnet-Inpainting](https://github.com/alimama-creative/FLUX-Controlnet-Inpainting)
(AlimamaCreative). Model weights are downloaded at runtime from Hugging Face:
[FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev),
[FLUX.1-dev-Controlnet-Inpainting-Beta](https://huggingface.co/alimama-creative/FLUX.1-dev-Controlnet-Inpainting-Beta),
[FLUX.1-Turbo-Alpha](https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha).

## Citation

If you use this pipeline or the generated dataset, please cite:

```bibtex
@misc{stern2025appreciateviewtaskawareevaluation,
      title={Appreciate the View: A Task-Aware Evaluation Framework for Novel View Synthesis},
      author={Saar Stern and Ido Sobol and Or Litany},
      year={2025},
      eprint={2511.12675},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2511.12675},
}
```
