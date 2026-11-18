#!/usr/bin/env bash
# Push code (not results) from the laptop to the VM. Usage: bash kimodo_lab/sync.sh [host]
set -euo pipefail
H=${1:-${KLAB_HOST:?set KLAB_HOST=user@gpu-host or pass the host}}
cd "$(dirname "$0")/.."
ssh -o BatchMode=yes $H 'mkdir -p ~/openlatent/research/privacy-obfuscation'
rsync -az --delete --exclude results --exclude private --exclude '__pycache__' --exclude '.DS_Store' --exclude 'kimodo_lab/out' \
  ./ $H:openlatent/research/privacy-obfuscation/
