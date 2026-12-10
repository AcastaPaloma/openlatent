#!/usr/bin/env bash
# pipeline13: learned obfuscators on the calibrated synthetic people. Fully trained privharness evaluations of the
# learned pool (BDQ -> x32 / x64) and the DINOv2 task mask (keep 25%, grey fill, alpha 1, as p11 on KTH), with
# raw, plain stick figure and the fixed motion map as references, on
#   kimodo_subtlereal_full  (subtle roster, KTH's 6 actions, camera realism)  and
#   kimodo_open_full        (subtle roster, 40 open prompts, realism + zoom).
# Two GPU jobs at a time (A100 40 GB). Each evaluation resumes: a finished eval/<name>/result.json is skipped.
set -uo pipefail
D=~/klab/datasets; R=~/klab/results; PO=~/openlatent/research/privacy-obfuscation
log() { echo "[$(date +%T)] $*" | tee -a $R/pipeline.log; }
cd $PO && export TQDM_DISABLE=1

# the task mask is not in the harness catalogue: add it to both plans (idempotent)
python3 - <<'EOF'
import json
for d in ("kimodo_subtlereal_full", "kimodo_open_full"):
    p = f"/home/ubuntu/klab/datasets/{d}/plan.json"
    plan = json.load(open(p))
    plan["candidates"]["taskmask_k25"] = dict(name="taskmask_k25", family="task mask (learned)",
        config={"type": "taskmask", "keep": 0.25, "fill": "gray"}, learned=True, needs=["video"],
        adv=dict(alpha=1.0, repeats=2))
    json.dump(plan, open(p, "w"), indent=1)
EOF

run() {  # $1 dataset  $2 candidate
  local root=$D/$1
  if [ -f $root/eval/$2/result.json ]; then log "skip $1/$2 (done)"; return 0; fi
  log "start $1/$2"
  python3 -m privharness evaluate $root $2 > $R/eval13_$1_$2.log 2>&1 && log "done $1/$2" || log "EVAL $1/$2 FAILED (see $R/eval13_$1_$2.log)"
}
export -f run log; export D R

JOBS=""
for c in raw bdq_down64 bdq_down32 taskmask_k25 pose motion_down32; do
  for d in kimodo_open_full kimodo_subtlereal_full; do JOBS+="$d $c"$'\n'; done
done
printf "%s" "$JOBS" | xargs -P 2 -L 1 bash -c 'run "$0" "$1"'

for d in kimodo_subtlereal_full kimodo_open_full; do
  python3 -m privharness report $D/$d > $R/report13_$d.log 2>&1 && log "report $d done" || log "REPORT $d FAILED"
done
log "pipeline13 finished"
