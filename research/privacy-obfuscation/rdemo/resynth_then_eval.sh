#!/usr/bin/env bash
# Re-perform every person of one rd set with Kimodo, then evaluate the arm. Usage: resynth_then_eval.sh <set> <gpu>
set -uo pipefail
S=$1; GPU=$2; D=~/klab/rd; R=~/klab/results; PO=~/openlatent/research/privacy-obfuscation
log() { echo "[$(date '+%F %T')] $*" | tee -a $R/pipeline.log; }
cd ~ && export PYTHONPATH=$PO TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=$GPU
log "resynth $S start"
~/klab/venv/bin/python -m rdemo.resynth $D/$S > $R/resynth_$S.log 2>&1 && log "resynth $S done" || { log "RESYNTH $S FAILED"; exit 1; }
cd $PO && python3 -m rdemo.run arm-plan $D/$S $D/${S}__resynth_gt
echo "$D/${S}__resynth_gt raw" > $R/jobs_resynth_$S.txt
python3 -m rdemo.run queue $R/jobs_resynth_$S.txt --gpus $GPU --per-gpu 1 --log $R/queue.log && log "resynth $S evaluated"
