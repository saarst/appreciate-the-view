This package orchestrates dataset generation and inpainting experiments.

## Source data

The pipeline downloads 3D models from [Google Scanned Objects (GSO)](https://app.gazebosim.org/GoogleResearch/fuel/collections/Google%20Scanned%20Objects),
which are released under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The generated dataset (rendered images and inpainted views) is derived from these assets.

## Vendored code

The directory `pipeline/flux/` contains code vendored from
[alimama-creative/FLUX-Controlnet-Inpainting](https://github.com/alimama-creative/FLUX-Controlnet-Inpainting)
(MIT-style / Apache-2.0 — see upstream for specifics). Imports were converted
to relative package imports; no other logic was changed.

## Model weights (downloaded at runtime)

| Asset | Source | License |
|-------|--------|---------|
| FLUX.1-dev | [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) | [FLUX.1 [dev] Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md) |
| FLUX.1-dev-Controlnet-Inpainting-Beta | [alimama-creative/FLUX.1-dev-Controlnet-Inpainting-Beta](https://huggingface.co/alimama-creative/FLUX.1-dev-Controlnet-Inpainting-Beta) | Same as FLUX.1 [dev] |
| FLUX.1-Turbo-Alpha | [alimama-creative/FLUX.1-Turbo-Alpha](https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha) | Same as FLUX.1 [dev] |

Before sharing the generated dataset, outputs, or models, review and comply with each upstream license and usage restriction.
