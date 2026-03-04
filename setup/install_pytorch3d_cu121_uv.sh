#!/usr/bin/env bash
set -euo pipefail

ENV_NAME=".venv-viewmatch"

uv venv "$ENV_NAME" --python 3.12
source "$ENV_NAME/bin/activate"

uv pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

uv pip install --extra-index-url https://miropsota.github.io/torch_packages_builder pytorch3d==0.7.9+pt2.5.1cu121

uv pip install diffusers==0.30.2 transformers==4.55.3 "tokenizers<0.22" accelerate safetensors pillow opencv-python sentencepiece protobuf peft

echo "[ok] Viewmatch env (PyTorch3D + Diffusers) ready at: $ENV_NAME"
