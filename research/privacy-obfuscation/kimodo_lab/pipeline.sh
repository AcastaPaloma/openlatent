#!/usr/bin/env bash
# Overnight pipeline on the GPU VM (run in tmux). Each step resumes from its own outputs.
#   1 wait for generation  2 render the six variants  3 demo attackers (background)
#   4 privharness screen on every variant  5 full privharness search on `full`
set -uo pipefail
G=~/klab/gen; D=~/klab/datasets; R=~/klab/results
PO=~/openlatent/research/privacy-obfuscation
mkdir -p $D $R
log() { echo "[$(date +%T)] $*" | tee -a $R/pipeline.log; }
until grep -q "all motions generated" $G/generate.log 2>/dev/null; do sleep 30; done
log "generation done: $(ls $G/motions/*/ | grep -c npz) motions"
cd ~ && export PYTHONPATH=$PO TQDM_DISABLE=1
~/klab/venv/bin/python -m kimodo_lab.build $G $D --workers 26 && log "build done" || { log "BUILD FAILED"; exit 1; }
nohup ~/klab/venv/bin/python -m kimodo_lab.attack $D $R/attack > $R/attack.log 2>&1 &
log "attackers started (pid $!)"
cd $PO
for v in full none body look habit style; do
  python3 -m privharness search $D/kimodo_$v --until screen > $R/screen_$v.log 2>&1 && log "screen $v done" || log "SCREEN $v FAILED (see $R/screen_$v.log)"
done
python3 -m privharness search $D/kimodo_full --parallel 2 --budget 8 > $R/search_full.log 2>&1 && log "search full done" || log "SEARCH full FAILED"
