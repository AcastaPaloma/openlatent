#!/usr/bin/env bash
# Full evaluation of pose_canon_fixedy on real KTH (screen: 91.9 vs pose_canon 89.2, overlapping intervals).
# raw and pose_canon evaluations are the archived ones (results/harness/kth_ilic/eval, same split and harness).
set -uo pipefail
R=~/klab/results; PO=~/openlatent/research/privacy-obfuscation
log() { echo "[$(date +%T)] $*" | tee -a $R/pipeline.log; }
until grep -q "screen kth done\|SCREEN kth FAILED" $R/pipeline.log; do sleep 30; done
cd $PO
python3 -m privharness evaluate ~/klab/datasets/kth_ilic pose_canon_fixedy > $R/eval_kth_fixedy.log 2>&1 \
  && log "eval kth pose_canon_fixedy done" || log "EVAL kth pose_canon_fixedy FAILED"
python3 -m privharness report ~/klab/datasets/kth_ilic > $R/report_kth.log 2>&1 && log "report kth done" || log "REPORT kth FAILED"
