#!/usr/bin/env bash
# Second KTH re-performance arm: recogniser trained on KTH's own train split (perceived joints, action labels only,
# cross-fitted), so the release does not depend on synthetic-to-real transfer.
set -uo pipefail
D=~/klab/rd; R=~/klab/results; PO=~/openlatent/research/privacy-obfuscation; K=$D/kth
log() { echo "[$(date '+%F %T')] $*" | tee -a $R/pipeline.log; }
export PYTHONPATH=$PO TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=0
cd $PO && python3 -m rdemo.recognise $K --tag kthrec > $R/recognise_kth_kthrec.log 2>&1 && log "kth recogniser trained on KTH: $(grep -h test $R/recognise_kth_kthrec.log)" \
  || { log "KTH RECOGNISER FAILED"; exit 1; }
cd ~ && ~/klab/venv/bin/python -m rdemo.resynth $K --action pred --pred-tag kthrec > $R/resynth_kthrec.log 2>&1 && log "resynth_pred_kthrec kth done" \
  || { log "RESYNTH KTHREC FAILED"; exit 1; }
cd $PO && python3 -m rdemo.run arm-plan $K ${K}__resynth_pred_kthrec
echo "${K}__resynth_pred_kthrec raw" > $R/jobs_kth2.txt
python3 -m rdemo.run queue $R/jobs_kth2.txt --gpus 0 --per-gpu 1 --log $R/queue.log && log "kth kthrec evaluated"
cd ~ && ~/klab/venv/bin/python -m rdemo.resynth $K --action pred --pred-tag kthrec --joints-only > $R/resynth_kthrec_joints.log 2>&1
cd $PO && python3 -m rdemo.traceattack $K --variants resynth_pred_kthrec >> $R/trace_kth.log 2>&1 && log "kth kthrec 3D-joint attack done"
