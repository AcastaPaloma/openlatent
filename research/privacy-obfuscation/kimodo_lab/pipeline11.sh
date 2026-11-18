#!/usr/bin/env bash
# v2 calibrated benchmark: 24 people x 6 KTH actions x 6 takes (takes 4,5 held out: n_test 288), subtle roster +
# camera realism + zoom +-25% (the setting that matched KTH). Reuses the 16 existing subtle personas' motions
# (identical seeds) and adds the rest. Each step resumes from its outputs.
set -uo pipefail
G=~/klab/gen_subtle; D=~/klab/datasets; R=~/klab/results; PO=~/openlatent/research/privacy-obfuscation
log() { echo "[$(date +%T)] $*" | tee -a $R/pipeline.log; }
cd ~ && export PYTHONPATH=$PO TQDM_DISABLE=1 TEXT_ENCODERS_DIR=~/klab/te
~/klab/venv/bin/python -m kimodo_lab.generate $G --strength subtle --plain-from ~/klab/gen --people 24 --takes 6 --batch 48 \
  > $G/stdout_v2.log 2>&1 && log "v2 generation done" || { log "V2 GENERATION FAILED"; exit 1; }
~/klab/venv/bin/python -m kimodo_lab.build $G $D --prefix kimodo_v2 --variants full,body,style,habit,look,none --takes 6 \
  --test-takes 4,5 --realism --zoom 0.25 --workers 26 > $R/build_v2.log 2>&1 && log "v2 build done" || { log "V2 BUILD FAILED"; exit 1; }
~/klab/venv/bin/python -m kimodo_lab.attack $D $R/attack_v2 --prefix kimodo_v2 --variants full,body,style,habit,look,none \
  --save-models full > $R/attack_v2.log 2>&1 && log "v2 attackers done" || log "V2 ATTACKERS FAILED"
cd $PO
for v in full none body; do
  python3 -m privharness search $D/kimodo_v2_$v --until screen > $R/screen_v2_$v.log 2>&1 && log "screen v2_$v done" \
    || log "SCREEN v2_$v FAILED"
done
