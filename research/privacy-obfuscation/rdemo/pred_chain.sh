#!/usr/bin/env bash
# Predicted-action re-performance for one set: recogniser -> (wait for oracle re-performance) -> re-perform with
# predicted actions -> video evaluation; single-person sets also get the 3D-joint attack.
# Usage: pred_chain.sh <set> <gpu> [single]
set -uo pipefail
S=$1; GPU=$2; SINGLE=${3:-}; D=~/klab/rd; R=~/klab/results; PO=~/openlatent/research/privacy-obfuscation
log() { echo "[$(date '+%F %T')] $*" | tee -a $R/pipeline.log; }
export PYTHONPATH=$PO TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=$GPU
cd $PO && python3 -m rdemo.recognise $D/$S > $R/recognise_$S.log 2>&1 && log "recogniser $S: $(grep -h test $R/recognise_$S.log)" \
  || { log "RECOGNISE $S FAILED"; exit 1; }
until grep -q "done:\|Traceback" $D/${S}__resynth_gt/resynth.log 2>/dev/null; do sleep 60; done
cd ~ && ~/klab/venv/bin/python -m rdemo.resynth $D/$S --action pred > $R/resynth_pred_$S.log 2>&1 && log "resynth_pred $S done" \
  || { log "RESYNTH_PRED $S FAILED"; exit 1; }
cd $PO && python3 -m rdemo.run arm-plan $D/$S $D/${S}__resynth_pred
if [ -n "$SINGLE" ]; then
  cd ~ && ~/klab/venv/bin/python -m rdemo.resynth $D/$S --action pred --joints-only > $R/resynth_pred_joints_$S.log 2>&1
  cd $PO && python3 -m rdemo.traceattack $D/$S --variants resynth_pred >> $R/trace_$S.log 2>&1 && log "trace attack resynth_pred $S done"
fi
echo "$D/${S}__resynth_pred raw" > $R/jobs_resynth_pred_$S.txt
python3 -m rdemo.run queue $R/jobs_resynth_pred_$S.txt --gpus $GPU --per-gpu 1 --log $R/queue.log && log "resynth_pred $S evaluated"
