<h1 align="center">
  Appreciate the View: A Task-Aware Evaluation Framework for Novel View Synthesis
</h1>

<p align="center">
  <strong>3DV 2026</strong>
</p>



<p align="center">
  <strong>Authors:</strong> Saar Stern<sup>1</sup>, Ido Sobol<sup>1</sup>, Or Litany<sup>1,2</sup><br>
  <sup>1</sup>Technion, <sup>2</sup>NVIDIA <br>  
</p>


<p align="center">
  <a href="https://arxiv.org/abs/2511.12675">
    <img src="https://img.shields.io/badge/arXiv-2511.12675-b31b1b.svg">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-blue.svg">
  </a>
  <a href="https://saarst.github.io/appreciate-the-view-website/">
    <img src="https://img.shields.io/badge/Project-Page-green.svg">
  </a>
</p>

## 🔭 Overview

This repository contains the official implementation of **PRISM**, a new evaluation framework for Novel View Synthesis (NVS).

**The Problem:**
Standard metrics like PSNR, SSIM, and FID often fail to assess NVS models correctly. They struggle to capture the nuanced relationship between the source image, the intended viewpoint change, and the generated output, often mis-ranking geometric inconsistencies or hallucinations.

**The Solution:**
We propose a **Task-Aware Evaluation Framework** that leverages features from a strong NVS foundation model (Zero123). By using these domain-specific features, we introduce two metrics that align closely with human preference:

1.  **$D_{PRISM}$ (Reference-Based):**
    * Measures the distance between a generated view and a ground truth view.
    * *Use case:* Benchmarking when paired ground truth data is available.

2.  **$MMD_{PRISM}$ (Reference-Free):**
    * A distribution-based score that evaluates quality and consistency without needing explicit image pairs.
    * *Use case:* Evaluating models on in-the-wild data where strictly paired references are difficult to obtain or align.

## Installation

```bash
# Create environment with Python 3.12
micromamba create -n prism python=3.12
micromamba activate prism

# Install PyTorch with CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Clone and install
git clone https://github.com/saarst/appreciate-the-view.git
cd appreciate-the-view
pip install -e .
```

## Quick Start

See [examples/quick_usage.py](examples/quick_usage.py) for a complete working example that demonstrates:
- Basic usage with automatic model downloading from HuggingFace Hub
- Creating random batches with configurable image sizes
- Computing embeddings for view synthesis
- Computing MMD (Maximum Mean Discrepancy) distances between batches

## Model Downloads

Models are automatically downloaded from HuggingFace Hub on first use. The repository contains:
- `zero1to3-xl/` - Zero123 XL diffusion backbone for view synthesis
- `dim_reducer.safetensors` - Lightweight MLP for dimensionality reduction

## Project Structure

```
appreciate-the-view/
├── prism/                    # Package code
│   ├── __init__.py
│   ├── embedders.py          # PRISMEmbedder, DimensionReduce
│   ├── diffusion_feature_extractor.py
│   ├── mmd_distance.py
│   └── pipeline_zero1to3.py

├── examples/
│   └── quick_usage.py        # Usage example
├── pyproject.toml
└── README.md
```

## Requirements

- Python 3.12+
- PyTorch 2.0+
- CUDA 11.8+ (for GPU support)
- transformers, diffusers, safetensors, huggingface_hub

## TODO 

- [ V ] Dataset - check out the new branch
- [ ] Evaluation code

## License

MIT

## Acknowledgements

This work builds upon :

[Zero123](https://github.com/cvlab-columbia/zero123)

[Zero123 hf implementation](https://github.com/kxhit/zero123-hf)

## Citation

If you use PRISM in your research, please cite:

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
