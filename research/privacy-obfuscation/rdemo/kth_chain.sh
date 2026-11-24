#!/usr/bin/env bash
# Real footage end to end on KTH (A100): perception -> raw + view-free stick + re-performance (synthetic-trained
# recogniser, no KTH labels used) -> privharness evaluations + 3D-joint attacker.
set -uo pipefail
D=~/klab/rd; R=~/klab/results; PO=~/openlatent/research/privacy-obfuscation; K=$D/kth
log() { echo "[$(date '+%F %T')] $*" | tee -a $R/pipeline.log; }
export PYTHONPATH=$PO TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=0
cd $PO && ~/percep/venv311/bin/python -m rdemo.kth_real ~/work/data/kth $K > $R/kth_perceive.log 2>&1 \
  && log "kth perceived: $(tail -1 $R/kth_perceive.log)" || { log "KTH PERCEPTION FAILED"; exit 1; }
python3 -m rdemo.run prep $K --cands raw,pose > $R/prep_kth.log 2>&1 && log "prep kth done" || { log "PREP KTH FAILED"; exit 1; }
cd ~ && ~/klab/venv/bin/python -m rdemo.build ~/klab/gen $D --sets kth --arms-only --arms canon3d_lift --workers 26 > $R/kth_arms.log 2>&1
cd $PO && python3 -m rdemo.recognise $K --model $D/mv_random/recogniser_gt.pt > $R/recognise_kth.log 2>&1 \
  && log "$(grep test $R/recognise_kth.log)" || { log "RECOGNISE KTH FAILED"; exit 1; }
cd ~ && ~/klab/venv/bin/python -m rdemo.resynth $K --action pred > $R/resynth_pred_kth.log 2>&1 && log "resynth_pred kth done" \
  || { log "RESYNTH KTH FAILED"; exit 1; }
cd $PO
for arm in canon3d_lift resynth_pred; do python3 -m rdemo.run arm-plan $K ${K}__$arm; done
printf "%s\n" "$K raw" "${K}__canon3d_lift raw" "${K}__resynth_pred raw" "$K pose" > $R/jobs_kth.txt
python3 -m rdemo.run queue $R/jobs_kth.txt --gpus 0 --per-gpu 2 --log $R/queue.log && log "kth evaluated"
cd ~ && ~/klab/venv/bin/python -m rdemo.resynth $K --action pred --joints-only > $R/resynth_pred_joints_kth.log 2>&1
cd $PO && python3 -m rdemo.traceattack $K --variants world_gt,canon_gt,resynth_pred > $R/trace_kth.log 2>&1 && log "kth 3D-joint attack done"
