#!/usr/bin/env bash
# Charades on the 4x A6000 host: perception in 4 shards -> merge -> profile/plan -> view-free stick of the perceived
# motion -> evaluations (raw, canon3d_lift, pose, bdq_down32) + 3D-joint attacker. Re-performance needs text prompts
# for Charades' 157 object actions (Kimodo's text encoder; not available without the Llama-3 decision).
set -uo pipefail
D=~/klab/rd; R=~/klab/results; PO=~/openlatent/research/privacy-obfuscation; C=$D/charades; CD=~/work/data/raw/charades
log() { echo "[$(date '+%F %T')] $*" | tee -a $R/pipeline.log; }
export PYTHONPATH=$PO TQDM_DISABLE=1
cd $PO
for k in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$k ~/percep/venv311/bin/python -m rdemo.charades_real perceive $CD $C --shard $k/4 > $R/charades_perceive_$k.log 2>&1 &
done
wait
log "charades perceived: $(grep -h 'done' $R/charades_perceive_*.log | tr '\n' ' ')"
python3 -m rdemo.charades_real merge $CD $C > $R/charades_merge.log 2>&1 && log "$(tail -1 $R/charades_merge.log)" || { log "CHARADES MERGE FAILED"; exit 1; }
CUDA_VISIBLE_DEVICES=0 python3 -m rdemo.run prep $C --cands raw,pose,bdq_down32 > $R/prep_charades.log 2>&1 && log "prep charades done" || { log "PREP CHARADES FAILED"; exit 1; }
cd ~ && ~/klab/venv/bin/python -m rdemo.build ~/klab/gen $D --sets charades --arms-only --arms canon3d_lift --workers 50 > $R/charades_arms.log 2>&1
cd $PO && python3 -m rdemo.run arm-plan $C ${C}__canon3d_lift
printf "%s\n" "${C}__canon3d_lift raw" "$C raw" "$C pose" "$C bdq_down32" > $R/jobs_charades.txt
python3 -m rdemo.run queue $R/jobs_charades.txt --gpus 0,1,2,3 --per-gpu 1 --log $R/queue.log && log "charades evaluated"
