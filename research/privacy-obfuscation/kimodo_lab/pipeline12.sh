#!/usr/bin/env bash
# Open-set motions: disguises at the trace level vs the video level, same 1920 motions (24 people x 40 prompts x 2).
set -uo pipefail
G=~/klab/gen_open; D=~/klab/datasets; R=~/klab/results; O=~/klab/open_traces; PO=~/openlatent/research/privacy-obfuscation
log() { echo "[$(date +%T)] $*" | tee -a $R/pipeline.log; }
until grep -q "open generation done\|OPEN GENERATION FAILED" $R/pipeline.log; do sleep 30; done
grep -q "OPEN GENERATION FAILED" $R/pipeline.log && exit 1
cd ~ && export PYTHONPATH=$PO TQDM_DISABLE=1 TEXT_ENCODERS_DIR=~/klab/te
~/klab/venv/bin/python -m kimodo_lab.traces extract $G $O --workers 24 > $R/open_extract.log 2>&1 \
  && log "open traces extracted" || { log "OPEN EXTRACT FAILED"; exit 1; }
~/klab/venv/bin/python -m kimodo_lab.open_video $G $D --workers 26 > $R/open_video_build.log 2>&1 \
  && log "open video built" || { log "OPEN VIDEO BUILD FAILED"; exit 1; }
~/klab/venv/bin/python -m kimodo_lab.traces attack $O > $R/open_traces_attack.log 2>&1 \
  && log "open trace attackers done" || log "OPEN TRACE ATTACKERS FAILED" &
~/klab/venv/bin/python -m kimodo_lab.attack $D $R/attack_open --prefix kimodo_open --variants full --save-models none \
  > $R/attack_open.log 2>&1 && log "open video attackers done" || log "OPEN VIDEO ATTACKERS FAILED"
wait
cd $PO
python3 -m privharness search $D/kimodo_open_full --until screen > $R/screen_open.log 2>&1 \
  && log "screen open_full done" || log "SCREEN open_full FAILED"
