#!/usr/bin/env bash
# Stretch experiment: Kimodo as the anonymiser (resynth.py), after the main build. Separate result files.
set -uo pipefail
G=~/klab/gen; D=~/klab/datasets; R=~/klab/results
PO=~/openlatent/research/privacy-obfuscation
log() { echo "[$(date +%T)] $*" | tee -a $R/pipeline.log; }
until grep -q "build done" $R/pipeline.log 2>/dev/null; do sleep 30; done
cd ~ && export PYTHONPATH=$PO TQDM_DISABLE=1
~/klab/venv/bin/python -m kimodo_lab.resynth $G $D --modes root,hands > $R/resynth.out 2>&1 && log "resynth done" || { log "RESYNTH FAILED"; exit 1; }
~/klab/venv/bin/python -m kimodo_lab.attack $D $R/attack_rs --variants rs_root,rs_hands --views raw,silhouette,stick,stick_canon \
  --save-models none > $R/attack_rs.log 2>&1 && log "attack rs done" || log "ATTACK RS FAILED"
cd $PO
for v in rs_root rs_hands; do
  python3 -m privharness search $D/kimodo_$v --until screen > $R/screen_$v.log 2>&1 && log "screen $v done" || log "SCREEN $v FAILED"
done
