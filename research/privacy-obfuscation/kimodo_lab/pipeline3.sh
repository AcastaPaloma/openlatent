#!/usr/bin/env bash
# Calibration run: subtle identity (milder style clauses, half-amplitude habits; same bodies and looks).
set -uo pipefail
G=~/klab/gen_subtle; D=~/klab/datasets; R=~/klab/results
PO=~/openlatent/research/privacy-obfuscation
log() { echo "[$(date +%T)] $*" | tee -a $R/pipeline.log; }
cd ~ && export PYTHONPATH=$PO TQDM_DISABLE=1 TEXT_ENCODERS_DIR=~/klab/te
mkdir -p $G
~/klab/venv/bin/python -m kimodo_lab.generate $G --strength subtle --plain-from ~/klab/gen --batch 48 > $G/stdout.log 2>&1 \
  && log "subtle generation done" || { log "SUBTLE GENERATION FAILED"; exit 1; }
until grep -q "build done" $R/pipeline.log 2>/dev/null; do sleep 30; done   # don't fight the main build for CPUs
~/klab/venv/bin/python -m kimodo_lab.build $G $D --prefix kimodo_subtle --variants full,style,habit --workers 26 \
  > $R/build_subtle.log 2>&1 && log "subtle build done" || { log "SUBTLE BUILD FAILED"; exit 1; }
~/klab/venv/bin/python -m kimodo_lab.attack $D $R/attack_subtle --prefix kimodo_subtle --variants full,style,habit \
  --save-models none > $R/attack_subtle.log 2>&1 && log "attack subtle done" || log "ATTACK SUBTLE FAILED"
cd $PO
python3 -m privharness search $D/kimodo_subtle_full --until screen > $R/screen_subtle_full.log 2>&1 \
  && log "screen subtle_full done" || log "SCREEN subtle_full FAILED"
