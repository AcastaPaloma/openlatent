#!/usr/bin/env bash
# pipeline12, reordered: trace attackers (GPU) run while the video renders (CPU); then video attackers + screen.
set -uo pipefail
G=~/klab/gen_open; D=~/klab/datasets; R=~/klab/results; O=~/klab/open_traces; PO=~/openlatent/research/privacy-obfuscation
log() { echo "[$(date +%T)] $*" | tee -a $R/pipeline.log; }
cd ~ && export PYTHONPATH=$PO TQDM_DISABLE=1 TEXT_ENCODERS_DIR=~/klab/te
( ~/klab/venv/bin/python -m kimodo_lab.traces attack $O > $R/open_traces_attack.log 2>&1 \
  && log "open trace attackers done" || log "OPEN TRACE ATTACKERS FAILED" ) &
~/klab/venv/bin/python -m kimodo_lab.open_video $G $D --workers 26 > $R/open_video_build.log 2>&1 \
  && log "open video built" || { log "OPEN VIDEO BUILD FAILED"; wait; exit 1; }
~/klab/venv/bin/python -m kimodo_lab.attack $D $R/attack_open --prefix kimodo_open --variants full --save-models none \
  > $R/attack_open.log 2>&1 && log "open video attackers done" || log "OPEN VIDEO ATTACKERS FAILED"
wait
cd $PO
python3 -m privharness search $D/kimodo_open_full --until screen > $R/screen_open.log 2>&1 \
  && log "screen open_full done" || log "SCREEN open_full FAILED"
