#!/usr/bin/env bash
# Rebuild ~/rdemo_local/venv on a Mac (Apple Silicon). Needs uv (brew install uv) and the copied sources in
# ~/rdemo_local/src (kimodo, SOMA-X). Same package set as the A100's ~/percep/venv311, minus CUDA.
set -euo pipefail
L=${RDEMO_LOCAL:-$HOME/rdemo_local}
cd "$L"
[ -d venv ] || uv venv -q --python 3.11 venv
. venv/bin/activate
uv pip install -q torch==2.7.0 torchvision==0.22.0 numpy scipy scikit-learn safetensors huggingface_hub av pillow \
  opencv-python-headless onnxruntime rtmlib warp-lang trimesh usd-core "imageio[ffmpeg]" rtree cholespy pandas
uv pip install -q "git+https://github.com/apple-aiml-research/ml-depth-pro-2"
uv pip install -q --no-deps -e src/SOMA-X
# Kimodo's optional C++ foot-skate cleanup (MotionCorrection) uses x86 SSE/AVX intrinsics and does not build on ARM;
# the pipeline checks for it (kimodo_lab.generate.postprocess_available) and runs without it.
SKIP_MOTION_CORRECTION_IN_SETUP=1 uv pip install -q -e src/kimodo
python -c "import torch, kimodo, soma, depth_pro_2, rtmlib; print('ok', torch.__version__, 'mps', torch.backends.mps.is_available())"
