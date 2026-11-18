#!/usr/bin/env bash
# H-zoom: KTH's camera distance/zoom varies a lot across scenarios; does that hide the pelvis-anchoring stature leak?
# Calibrated roster (subtle + realism) with +-25% camera distance per clip, harness screen only.
set -uo pipefail
G=~/klab/gen_subtle; D=~/klab/datasets; R=~/klab/results; PO=~/openlatent/research/privacy-obfuscation
log() { echo "[$(date +%T)] $*" | tee -a $R/pipeline.log; }
cd ~ && export PYTHONPATH=$PO TQDM_DISABLE=1
~/klab/venv/bin/python -m kimodo_lab.build $G $D --prefix kimodo_subtlezoom --variants full --realism --zoom 0.25 --workers 20 \
  > $R/build_subtlezoom.log 2>&1 && log "subtlezoom build done" || { log "SUBTLEZOOM BUILD FAILED"; exit 1; }
cd $PO
python3 -m privharness search $D/kimodo_subtlezoom_full --until screen > $R/screen_subtlezoom.log 2>&1 \
  && log "screen subtlezoom_full done" || log "SCREEN subtlezoom_full FAILED"
