#!/usr/bin/env bash
# After the main attacker run: `full`'s stick_canon was computed with the hip-anchored skeleton (pre-fix extras), so
# relabel it stick_canon_hips; then recompute every stick_canon cell on canon_v2 extras and add stick_canon_hips.
set -uo pipefail
R=~/klab/results; D=~/klab/datasets; PO=~/openlatent/research/privacy-obfuscation
log() { echo "[$(date +%T)] $*" | tee -a $R/pipeline.log; }
# anchored: the main run's command line ends in ".../results/attack" (a trailing-space pattern never matched, so the
# first launch of this script did not wait; it was stopped before writing anything but a relabel)
while pgrep -f "kimodo_lab.attack $D $R/attack\$" >/dev/null; do sleep 30; done
log "main attackers done"
~/klab/venv/bin/python - <<PY
import json, os
p = "$R/attack/attack_results.json"; r = json.load(open(p))
# full's first stick_canon used the canonical skeleton on the TRUE hips with the true camera = stick_canon_hips
if not any(k.startswith("full/stick_canon_hips/") for k in r):
    for k in [k for k in r if k.startswith("full/stick_canon/")]:
        r[k.replace("/stick_canon/", "/stick_canon_hips/")] = dict(r.pop(k), note="computed before canon_v2 extras")
# every other stick_canon cell may predate canon_v2 (own camera for the neutral body): recompute them all
for k in [k for k in r if "/stick_canon/" in k]:
    r.pop(k)
json.dump(r, open(p, "w"), indent=1)
m = "$R/attack/models"
for t in ("identity", "action"):
    if os.path.exists(f"{m}/stick_canon_{t}.pt") and not os.path.exists(f"{m}/stick_canon_hips_{t}.pt"):
        os.replace(f"{m}/stick_canon_{t}.pt", f"{m}/stick_canon_hips_{t}.pt")
print("relabelled; stick_canon cleared")
PY
cd ~ && export PYTHONPATH=$PO TQDM_DISABLE=1
~/klab/venv/bin/python -m kimodo_lab.attack $D $R/attack --views stick_canon,stick_canon_hips > $R/attack_canon.log 2>&1 \
  && log "canon attackers done" || log "CANON ATTACKERS FAILED"
