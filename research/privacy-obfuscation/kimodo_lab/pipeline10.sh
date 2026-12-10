#!/usr/bin/env bash
# H-tilt: KTH's camera height/tilt varies across scenarios; does that hide the pelvis-anchoring leak?
# Calibrated roster + realism + zoom +-25% + camera height 0.6-1.8 m / elevation -5..15 deg; harness screen.
set -uo pipefail
G=~/klab/gen_subtle; D=~/klab/datasets; R=~/klab/results; PO=~/openlatent/research/privacy-obfuscation
log() { echo "[$(date +%T)] $*" | tee -a $R/pipeline.log; }
while tmux has-session -t pipe2 2>/dev/null; do sleep 30; done   # keep <= 3 GPU jobs (OOM at 11:48)
cd ~ && export PYTHONPATH=$PO TQDM_DISABLE=1
~/klab/venv/bin/python -m kimodo_lab.build $G $D --prefix kimodo_subtletilt --variants full --realism --zoom 0.25 --tilt \
  --workers 20 > $R/build_subtletilt.log 2>&1 && log "subtletilt build done" || { log "SUBTLETILT BUILD FAILED"; exit 1; }
cd $PO
python3 -m privharness search $D/kimodo_subtletilt_full --until screen > $R/screen_subtletilt.log 2>&1 \
  && log "screen subtletilt_full done" || log "SCREEN subtletilt_full FAILED"
