#!/usr/bin/env bash
# Laptop (macOS/CPU) env for the Identity Lab demo: SOMA-X skinning + Kimodo diffusion on CPU, no Llama.
#   bash kimodo_lab/laptop_setup.sh            -> ~/.venvs/kimodo_lab (~1 GB) + ~/.cache/kimodo_lab/src (~0.2 GB)
# SOMA-X assets (~0.8 GB) and the Kimodo checkpoint (~1.1 GB) come from Hugging Face into ~/.cache/huggingface on
# first use (already there if the demo ran before). Kimodo's compiled foot-skate cleanup is skipped on the laptop.
set -euo pipefail
V=${KLAB_VENV:-$HOME/.venvs/kimodo_lab}
SRC=${KLAB_SRC:-$HOME/.cache/kimodo_lab/src}
mkdir -p "$SRC"
[ -d "$SRC/kimodo" ] || git clone -q --depth 1 https://github.com/nv-tlabs/kimodo.git "$SRC/kimodo"
[ -d "$V" ] || uv venv -q -p 3.11 "$V"
# shellcheck disable=SC1091
. "$V/bin/activate"
uv pip install -q torch numpy scipy trimesh warp-lang Pillow "imageio[ffmpeg]" omegaconf einops huggingface_hub tqdm \
  peft transformers gradio_client hydra-core usd-core pytest py-soma-x
SKIP_MOTION_CORRECTION_IN_SETUP=1 uv pip install -q --no-deps -e "$SRC/kimodo"
python -c "import soma, kimodo, torch; print('kimodo_lab env ok:', torch.__version__)"
echo "activate with: . $V/bin/activate   then (from research/privacy-obfuscation): python -m kimodo_lab.demo.server --kimodo"
