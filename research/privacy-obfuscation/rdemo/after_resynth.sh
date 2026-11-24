#!/usr/bin/env bash
# After rdemo.resynth finished a single-person set: save re-performed joints, run the 3D-joint attacker on them.
set -uo pipefail
S=$1; GPU=$2; D=~/klab/rd; R=~/klab/results; PO=~/openlatent/research/privacy-obfuscation
until grep -q "done:\|Traceback" $D/${S}__resynth_gt/resynth.log 2>/dev/null; do sleep 60; done
cd ~ && PYTHONPATH=$PO ~/klab/venv/bin/python -m rdemo.resynth $D/$S --joints-only > $R/resynth_joints_$S.log 2>&1
cd $PO && CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$PO python3 -m rdemo.traceattack $D/$S --variants resynth_gt >> $R/trace_$S.log 2>&1
echo "[$(date '+%F %T')] trace attack on resynth_gt $S done" >> $R/pipeline.log
