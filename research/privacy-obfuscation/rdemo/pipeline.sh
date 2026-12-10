#!/usr/bin/env bash
# Robust-demo round 1 on one host: render sets -> profile/plan -> ground-truth arms -> evaluation queue.
#   bash rdemo/pipeline.sh <sets> <gpus> <per_gpu> <workers>
#   A6000 x4: bash rdemo/pipeline.sh mv_random,mv_cross,mv_ownroom,mv_none 0,1,2,3 1 50
#   A100:     bash rdemo/pipeline.sh mp 0 2 28
# Resumable: rendered clips, profiles, plans, arms and finished evals are all skipped on a rerun.
set -uo pipefail
SETS=$1; GPUS=$2; PER=$3; WORKERS=$4
G=~/klab/gen; D=~/klab/rd; R=~/klab/results; PO=~/openlatent/research/privacy-obfuscation
mkdir -p $D $R
log() { echo "[$(date '+%F %T')] $*" | tee -a $R/pipeline.log; }
cd $PO && export TQDM_DISABLE=1 PYTHONPATH=$PO
n=$(ls $G/motions/styled 2>/dev/null | wc -l)
[ "$n" -ge 576 ] || { log "only $n styled motions in $G: generation not finished"; exit 1; }

log "render $SETS"
~/klab/venv/bin/python -m rdemo.build $G $D --sets $SETS --workers $WORKERS > $R/build_${SETS//,/_}.log 2>&1 \
  && log "rendered $SETS" || { log "RENDER FAILED (see build log)"; exit 1; }

IFS=, read -ra S <<< "$SETS"; IFS=, read -ra GP <<< "$GPUS"
i=0
for s in "${S[@]}"; do  # profiles in parallel, one per GPU
  ( CUDA_VISIBLE_DEVICES=${GP[$((i % ${#GP[@]}))]} python3 -m rdemo.run prep $D/$s > $R/prep_$s.log 2>&1 \
      && log "prep $s done" || log "PREP $s FAILED" ) &
  i=$((i + 1))
  [ $((i % ${#GP[@]})) -eq 0 ] && wait
done
wait

JOBS=$R/jobs_${SETS//,/_}.txt
: > $JOBS
for s in "${S[@]}"; do
  for arm in canon3d_gt canon3d_gt_trueview; do
    python3 -m rdemo.run arm-plan $D/$s $D/${s}__$arm
  done
done
# most informative first: the view-free upper bound, the raw reference, then the deployable baselines
for c in canon3d_gt raw pose bdq_down32 canon3d_gt_trueview pose_canon blur8; do
  for s in "${S[@]}"; do
    [ "$s" = mv_none ] && [[ ! " canon3d_gt raw " =~ " $c " ]] && continue
    case $c in canon3d_gt*) echo "$D/${s}__$c raw" ;; *) echo "$D/$s $c" ;; esac >> $JOBS
  done
done
log "queue: $(wc -l < $JOBS) evaluations on gpus $GPUS x $PER"
python3 -m rdemo.run queue $JOBS --gpus $GPUS --per-gpu $PER --log $R/queue.log
python3 -m rdemo.run status $D --md $R/status.md > /dev/null
log "pipeline $SETS finished"
