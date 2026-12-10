#!/usr/bin/env bash
# H-range: is the synthetic stature spread wider than KTH's? Same subtle roster/motions, body shapes scaled x0.6
# (height SD ~12 cm -> ~7 cm), realism + zoom; harness screen. If the pose_canon vs _fixedy gap shrinks toward KTH's
# ~3 points, stature spread explains the transfer gap.
set -uo pipefail
G=~/klab/gen_subtle_narrow; D=~/klab/datasets; R=~/klab/results; PO=~/openlatent/research/privacy-obfuscation
log() { echo "[$(date +%T)] $*" | tee -a $R/pipeline.log; }
mkdir -p $G/motions
ln -sfn ~/klab/gen_subtle/motions/styled $G/motions/styled
ln -sfn ~/klab/gen/motions/plain $G/motions/plain
ln -sfn ~/klab/gen_subtle/text $G/text
python3 - <<PY
import json
p = json.load(open("/home/ubuntu/klab/gen_subtle/personas.json"))
for d in p:
    d["shape"] = [0.6 * v for v in d["shape"]]
json.dump(p, open("$G/personas.json", "w"), indent=1)
print("narrow personas written")
PY
cd ~ && export PYTHONPATH=$PO TQDM_DISABLE=1
~/klab/venv/bin/python -m kimodo_lab.build $G $D --prefix kimodo_subtlenarrow --variants full --realism --zoom 0.25 --workers 20 \
  > $R/build_subtlenarrow.log 2>&1 && log "subtlenarrow build done" || { log "SUBTLENARROW BUILD FAILED"; exit 1; }
cd $PO
python3 -m privharness search $D/kimodo_subtlenarrow_full --until screen > $R/screen_subtlenarrow.log 2>&1 \
  && log "screen subtlenarrow_full done" || log "SCREEN subtlenarrow_full FAILED"
