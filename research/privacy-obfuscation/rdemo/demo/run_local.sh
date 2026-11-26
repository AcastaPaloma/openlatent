#!/usr/bin/env bash
# Run the robust demo on this Mac (Apple GPU via MPS, CPU fallback), fully offline, from ~/rdemo_local.
#
#   bash rdemo/demo/run_local.sh                      # web demo on http://localhost:8790
#   bash rdemo/demo/run_local.sh pipeline in.mp4 out/ # one video from the command line
#   RDEMO_OPEN=1 bash rdemo/demo/run_local.sh         # open-vocabulary mode (TMR over 203 prompts)
#   bash rdemo/demo/run_local.sh showcase.server      # every method side by side (rdemo/showcase)
#
# ~/rdemo_local holds everything the VMs had for the demo (see rdemo/demo/LOCAL.md):
#   venv/            Python 3.11 env (rdemo/demo/setup_local.sh rebuilds it)
#   src/             Kimodo and SOMA-X sources, copied from the A100 (installed editable into venv/)
#   hf/              Hugging Face cache: Kimodo-SOMA-RP-v1, TMR-SOMA-RP-v1, SOMA-X
#   torch/hub/checkpoints/  DepthPro2 (depthpro2-b) and rtmlib's YOLOX + RTMPose ONNX models
#   ckpt/vp3d_coco.bin      VideoPose3D lifter
#   gen/             Kimodo text-embedding cache, personas, TMR prompt bank (no Llama needed)
#   models/          recogniser_kthrec.pt (KTH 6 actions), refiner_real.pt (open mode)
set -euo pipefail
L=${RDEMO_LOCAL:-$HOME/rdemo_local}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)  # research/privacy-obfuscation
export TORCH_HOME=$L/torch HF_HUB_CACHE=$L/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export RDEMO_GEN=$L/gen RDEMO_VP3D=$L/ckpt/vp3d_coco.bin RDEMO_JOBS=$L/demo_jobs
export RDEMO_RECOGNISER=${RDEMO_RECOGNISER:-$L/models/recogniser_kthrec.pt}
export RDEMO_REFINER=${RDEMO_REFINER:-$L/models/refiner_real.pt}
export PYTORCH_ENABLE_MPS_FALLBACK=1  # ops MPS lacks run on the CPU instead of failing
mode=${1:-server}
[ $# -gt 0 ] && shift
cd "$ROOT"
case $mode in *.*) mod=rdemo.$mode ;; *) mod=rdemo.demo.$mode ;; esac  # e.g. showcase.server
[ "${mod#rdemo.showcase}" != "$mod" ] && export RDEMO_MAX_PEOPLE=${RDEMO_MAX_PEOPLE:-4}  # showcase: 4 most visible people
exec env PYTHONPATH=. "$L/venv/bin/python" -m "$mod" "$@"
