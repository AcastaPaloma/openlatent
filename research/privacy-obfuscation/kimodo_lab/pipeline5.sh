#!/usr/bin/env bash
# H-canon on real data: KTH (ilic split, as in results/harness/kth_ilic) screened with the re-anchored canonical stick
# figures (pose_canon_fixed / pose_canon_fixedy) next to the original pose_canon.
set -uo pipefail
R=~/klab/results; PO=~/openlatent/research/privacy-obfuscation
log() { echo "[$(date +%T)] $*" | tee -a $R/pipeline.log; }
cd $PO
bash scripts/download_data.sh kth > $R/kth_download.log 2>&1 && log "kth downloaded" || { log "KTH DOWNLOAD FAILED"; exit 1; }
python3 -c "from ppv import kth; import os; kth.prepare(os.path.expanduser('~/work/data/raw/kth'), os.path.expanduser('~/work/data/kth'))" \
  > $R/kth_prepare.log 2>&1 && log "kth prepared" || { log "KTH PREPARE FAILED"; exit 1; }
python3 -m privharness adapt kth ~/klab/datasets/kth_ilic --split ilic > $R/kth_adapt.log 2>&1 && log "kth adapted" \
  || { log "KTH ADAPT FAILED"; exit 1; }
python3 -m privharness search ~/klab/datasets/kth_ilic --until screen > $R/screen_kth.log 2>&1 && log "screen kth done" \
  || log "SCREEN kth FAILED"
