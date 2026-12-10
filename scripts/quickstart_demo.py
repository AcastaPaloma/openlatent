"""Proof of concept that runs in under a minute with no dataset: score three releases of a synthetic cohort.

    uv run python scripts/quickstart_demo.py

A fake ChestX-ray14-shaped cohort (300 patients, 1-6 images each) gets features that mix a per-patient
identity vector, a sex/age signal and noise (``openlatent.data.synthetic``). Three releases turn the
identity part down: 1.0 (raw), 0.3 and 0.0. Each is scored by the same deterministic harness used on real
data, then compared with the raw release.

What it shows:
- re-identification falls to chance as the identity part is removed, and the harness reports how much
  leakage was removed relative to chance;
- sex and age are still readable from every release: removing identity from re-ID does not remove
  demographics, which is why the harness scores them separately;
- the same features give a byte-identical report (the regression-test property).

The numbers are about synthetic data only. Real results are in deliverables/README.md.
"""

from __future__ import annotations

import json

from openlatent.data.chestxray14 import make_splits
from openlatent.data.synthetic import fake_features, fake_metadata
from openlatent.harness import compare_reports, run_report


def main() -> None:
    meta = fake_metadata(n_patients=300, seed=0)
    splits = make_splits(meta, test_frac=0.5)
    ids = list(meta["image_id"])

    releases = {"raw (identity 1.0)": 1.0, "partial (identity 0.3)": 0.3, "removed (identity 0.0)": 0.0}
    reports = {name: run_report(fake_features(meta, identity=w, seed=0), ids, meta, splits) for name, w in releases.items()}
    raw = reports["raw (identity 1.0)"]

    r = raw["reid"]
    print(f"Synthetic cohort: {r['n_gallery']} gallery patients, {r['n_query']} queries. "
          f"Chance: re-ID top-1 {r['chance_top1']:.3f}, sex AUC 0.5, age R2 0.\n")
    head = f"{'release':<24}{'re-ID top-1':>12}{'verif. AUC':>12}{'sex AUC':>10}{'age R2':>9}{'HSIC id':>9}{'leakage removed':>17}"
    print(head)
    print("-" * len(head))
    for name, rep in reports.items():
        removed = compare_reports(raw, rep)["privacy"]["reid.top1"]["leakage_removed"] if rep is not raw else 0.0
        print(f"{name:<24}{rep['reid']['top1']:>12.3f}{rep['reid']['verification_auc']:>12.3f}"
              f"{rep['sex_probe']['auc']:>10.3f}{rep['age_probe']['r2']:>9.3f}"
              f"{rep['identity_alignment']['rbf']:>9.3f}{removed:>17.2f}")

    again = run_report(fake_features(meta, identity=1.0, seed=0), ids, meta, splits)
    same = json.dumps(again, sort_keys=True) == json.dumps(raw, sort_keys=True)
    print(f"\nRe-scoring the raw release gives a byte-identical report: {same}")
    print("Leakage removed = (before - after) / (before - chance) for re-ID top-1; 1 = reduced to guessing.")


if __name__ == "__main__":
    main()
