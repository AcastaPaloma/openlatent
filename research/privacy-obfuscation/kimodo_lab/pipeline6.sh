#!/usr/bin/env bash
# H-noise: does camera realism (moving textured background, sensor noise, JPEG) close the motion-map gap to KTH?
set -uo pipefail
G=~/klab/gen_subtle; D=~/klab/datasets; R=~/klab/results; PO=~/openlatent/research/privacy-obfuscation
log() { echo "[$(date +%T)] $*" | tee -a $R/pipeline.log; }
cd ~ && export PYTHONPATH=$PO TQDM_DISABLE=1
~/klab/venv/bin/python -m kimodo_lab.build $G $D --prefix kimodo_subtlereal --variants full --realism --workers 20 \
  > $R/build_subtlereal.log 2>&1 && log "subtlereal build done" || { log "SUBTLEREAL BUILD FAILED"; exit 1; }
~/klab/venv/bin/python -m kimodo_lab.attack $D $R/attack_subtle --prefix kimodo_subtlereal --variants full \
  --views raw,motion8,silhouette,stick_canon,stick_canon_hips --save-models none > $R/attack_subtlereal.log 2>&1 \
  && log "attack subtlereal done" || log "ATTACK SUBTLEREAL FAILED"
cd $PO
python3 -m privharness search $D/kimodo_subtlereal_full --until screen > $R/screen_subtlereal.log 2>&1 \
  && log "screen subtlereal_full done" || log "SCREEN subtlereal_full FAILED"
