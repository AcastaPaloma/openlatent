#!/usr/bin/env bash
# Pull what the demo needs from the GPU VM (~50 MB): personas, held-out motions (take 3), text-embedding cache,
# attacker weights and result tables. Usage: bash kimodo_lab/demo/fetch.sh [host]
set -euo pipefail
H=${1:-${KLAB_HOST:?set KLAB_HOST=user@gpu-host or pass the host}}
D="$(cd "$(dirname "$0")" && pwd)/data"
mkdir -p "$D"
rsync -az "$H:klab/gen/personas.json" "$D/"
rsync -az --include='*/' --include='*_3.npz' --exclude='*' "$H:klab/gen/motions/" "$D/motions/"
rsync -az "$H:klab/gen/text/" "$D/text/"
rsync -az "$H:klab/results/attack/models/" "$D/models/" 2>/dev/null || echo "no attacker models yet"
rsync -az "$H:klab/results/attack/attack_results.json" "$D/" 2>/dev/null || echo "no attacker results yet"
du -sh "$D"
