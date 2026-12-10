#!/usr/bin/env bash
# Run every test suite in the repository on CPU, with no datasets or GPUs.
#
#   uv sync --all-groups      # once
#   scripts/run_all_tests.sh
#
# Suites that need heavy optional packages (torch, Kimodo/SOMA-X) skip those
# tests cleanly instead of failing; the count of skips is printed per suite.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN=(uv run --project "$ROOT" --all-groups python -m pytest -q -rs)
status=0

suite() {
  local name="$1" dir="$2"; shift 2
  echo
  echo "=== $name ($dir)"
  local rc=0
  (cd "$ROOT/$dir" && "${RUN[@]}" "$@") || rc=$?
  # pytest exits 5 when every test was skipped (missing optional package): not a failure
  if [ "$rc" -ne 0 ] && [ "$rc" -ne 5 ]; then
    status=1
  fi
}

suite "OpenLatent scoring harness"          .                                     tests
suite "Attacker suite and certificate"      research/adversarial/src              s_suite/tests
suite "Video harness, Kimodo lab, web UI"   research/privacy-obfuscation          tests
suite "Ilic et al. replication helpers"     replication/selective-privacy         tests

echo
if [ "$status" -eq 0 ]; then echo "All suites passed."; else echo "Some suites FAILED."; fi
exit "$status"
