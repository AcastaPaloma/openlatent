# OpenLatent

**Measuring and removing identity in learned representations.**\
Kuan Yi Wang, Abigail Gao, Rachel Wang, Bryan Lin (equal contribution) · University of Waterloo\
RBC Borealis Let's SOLVE it mentorship program, 2026

[![tests](https://github.com/AcastaPaloma/openlatent/actions/workflows/tests.yml/badge.svg)](https://github.com/AcastaPaloma/openlatent/actions/workflows/tests.yml)

Systems increasingly share a learned representation `z = E(x)` instead of raw data. A private release should keep
the task (the action, the diagnosis) and remove the person. Published defences report near-chance identity, but
they measure it with a *frozen* attacker trained on raw data. This project measures identity the way a real
adversary would get at it, by retraining on the release, and builds a release that survives that.

**Final deliverables** (one-page summary, final deck, talk script, proof-of-concept list and a map from every
headline number to its evidence): [`deliverables/`](deliverables/README.md).

## Results at a glance

| Question | Result | Evidence |
|---|---|---|
| Do standard video filters hide people from a retrained attacker? | No: 92–99% of KTH people re-identified through blur, pixelation, frame difference, ×16 downsampling (chance 4%). Frozen attackers understate leakage by a median 40.6 points over 151 runs. | [`frozen_attackers.md`](research/privacy-obfuscation/results/frozen_attackers.md) |
| Does a published video defence (Ilic et al., CVPR 2024) replicate? | Action accuracy yes (88.3 vs 88.7%); privacy no (78.3% identity vs 5.5% reported). | [`replication/selective-privacy`](replication/selective-privacy/README.md) |
| Can identity be removed but the action kept? | Kimodo re-performance: KTH identity 99.3 → 5.6% (video attacker), 47.2 → 3.2% (3D-joint attacker), 82.9% of actions kept (provisional), 1.45× real time. | [`rdemo/SUMMARY.md`](research/privacy-obfuscation/rdemo/SUMMARY.md) |
| What gives people away in motion? | Body shape is easy to hide once standardised (55 → 5%); motion style survives (42%). | [`kimodo_lab` results](research/privacy-obfuscation/results/kimodo_lab/SUMMARY.md) |
| Do learned chest-CT adapters beat cheap floors? | Pre-registered rule not met. Best adapter: cross-visit linkage 0.353 → 0.126 at full utility, still 3× the metadata floor. | [`CT experiment`](CT%20experiment/README.md) |
| Do published wearable and chest X-ray defences hold? | IMU: claimed under 7%, retrained attackers 83–98%. Chest X-ray: raw, 4× and defended images linked at ≈ 0.98 AUC. | [`research/SUMMARY.md`](research/SUMMARY.md) |

None of these releases is claimed to be anonymous: privacy is measured against the attackers tried.

## Quick start

```bash
uv sync --all-groups
uv run python scripts/quickstart_demo.py   # no data needed: scores three synthetic releases in ~5 s
scripts/run_all_tests.sh                   # every CPU test suite (117 tests, ~1 min)
```

## Repository map

| Path | What |
|---|---|
| `src/openlatent/`, `tests/` | The **OpenLatent scoring harness** (below): deterministic before/after privacy and utility scores, CLI |
| `research/privacy-obfuscation/` | Video privacy: `ppv` training/eval harness, `privharness` (dataset → obfuscator recommendation, web UI), `kimodo_lab` (Identity Lab), `rdemo` (Kimodo re-performance pipeline and showcase), `human_study`, every config, log and result |
| `research/adversarial/` | Programme 2: robust attacker suite and leak certificate, re-audits of wearable IMU and chest X-ray defences |
| `research/fields/` | Programme 1: learned "keep the label, hide the source" adapters in five other fields (pathology, emotion, retrieval, single-cell, cell painting) |
| `CT experiment/` | Chest-CT latent adapters on CT-RATE: pre-registration, sealed results, 8×A100 reproduction |
| `replication/selective-privacy/` | Replication of Ilic et al. (CVPR 2024) on KTH |
| `research/SUMMARY.md`, `READING_GUIDE.md`, `EXPERIMENTS.md` | Scoped summary of programmes 1 and 2, reading order, index of every experiment |
| `docs/` | Design docs, maintained-repo survey, dataset licence whitelist, results summary PDF |
| `deliverables/` | Final one-pager, deck, talk script, submission index |

Research rules followed throughout: pre-registration before numbers, sealed test sets, cheap floors first,
best-of-K retrained attackers, and journals that record every correction and retraction.

## Tests

`scripts/run_all_tests.sh` runs four suites on CPU with no datasets, and GitHub Actions runs it on every push:

| Suite | Tests |
|---|---|
| OpenLatent harness (`tests/`) | 22 |
| Attacker suite and certificate (`research/adversarial/src/s_suite/tests/`) | 56 |
| Video harness, Kimodo lab, web UI (`research/privacy-obfuscation/tests/`) | 39 (+2 that need Kimodo) |
| Replication helpers (`replication/selective-privacy/tests/`) | skip without torch |

GPU experiments are not run in CI; their configs, logs and result files are committed next to the code.

## Data and weights

No dataset is redistributed (see [`docs/data_licences/WHITELIST.md`](docs/data_licences/WHITELIST.md)). KTH,
UCF101 and HMDB51 download with `research/privacy-obfuscation/scripts/download_data.sh`; ChestX-ray14 comes from
the NIH (below); CT-RATE is gated on Hugging Face. Checkpoints and job outputs for programmes 1 and 2 are on
Hugging Face at [`KuanKuanKuan/openlatent-fields`](https://huggingface.co/KuanKuanKuan/openlatent-fields).

ChestX-ray14: Wang et al., *ChestX-ray8: Hospital-scale chest X-ray database and benchmarks*, CVPR 2017; NIH
Clinical Center.

## Team

Kuan Yi Wang, Abigail Gao, Rachel Wang and Bryan Lin, University of Waterloo, with equal contribution. Built for
the RBC Borealis Let's SOLVE it mentorship program.

---

## OpenLatent scoring harness

Deterministic before/after privacy scoring for raw inputs `x` and learned latents `z = E(x)`.
The same feature file in gives a byte-identical report out, so the score works as a
regression test after every encoder change.

This is the cheap, repeatable layer. Every number here is a **lower bound** on leakage:
an encoder trained against an adversary can fool fixed scorers while identity is still
recoverable. Headline claims still need the best of 5+ freshly trained attackers and a
reconstruction-then-re-ID attack.

### ChestX-ray14 workflow

Download `Data_Entry_2017_v2020.csv`, `test_list.txt` and the image folders from the
[NIH box](https://nihcc.app.box.com/v/ChestXray-NIHCC). Keep data under `data/` (git-ignored).

```bash
# 1. Patient-disjoint splits; eval = the official (patient-wise) test list
uv run openlatent splits --meta data/Data_Entry_2017_v2020.csv --test-list data/test_list.txt --out runs/splits.csv

# 2. "Before" features. Raw pixels are a weak baseline; better: embeddings from a
#    frozen re-ID network, saved with openlatent.features.save_features.
uv run openlatent pixels --splits runs/splits.csv --images data/images --size 64 --out runs/x.npy

# 3. "After" features: encode the eval images with your encoder, cache to disk once
#    (save_features(path, z, image_ids) writes z.npy + z.ids.txt).

# 4. Score both the same way, then compare
uv run openlatent score --meta data/Data_Entry_2017_v2020.csv --splits runs/splits.csv --features runs/x.npy --out runs/x.json
uv run openlatent score --meta data/Data_Entry_2017_v2020.csv --splits runs/splits.csv --features runs/z.npy --out runs/z.json
uv run openlatent compare --before runs/x.json --after runs/z.json \
  --x-features runs/x.npy --z-features runs/z.npy \
  --meta data/Data_Entry_2017_v2020.csv --splits runs/splits.csv --out runs/compare.json
```

### Splits (`data/chestxray14.py`)

| Column | Values | Rule |
|---|---|---|
| `split` | `encoder_train`, `encoder_val`, `eval` | eval = official test list (or a hash of patient ID); val = hash of patient ID |
| `probe_role` | `fit`, `test` | eval patients split 50/50 by hash; probes fit on one half, scored on the other |
| `reid_role` | `gallery`, `query` | eval patients with 2+ images; earliest follow-up is the gallery item, the rest are queries |

Hashes are SHA-256 of `salt:patient_id`, so assignments do not depend on row order,
`PYTHONHASHSEED` or which images are present.

### Scorers

| Report key | What | Chance | Deterministic because |
|---|---|---|---|
| `reid` | cosine kNN re-ID: top-k, MRR, verification AUC | 1/gallery, H(n)/n, 0.5 | no training; ties use their expected rank, so a constant `z` scores exactly chance; impostor pairs use a fixed seed |
| `sex_probe` | logistic probe, ROC AUC | 0.5 | convex; C picked by patient-grouped CV with fixed folds |
| `age_probe` | ridge probe, R² | 0 | closed form; alpha picked the same way |
| `identity_alignment` | normalized unbiased HSIC between a kernel on features and 1[same patient] | 0 | closed form on a hash-chosen subsample of whole patients |
| `findings_probe` | 14 logistic probes, mean disease AUC (utility) | 0.5 | as above |
| `x_vs_z` (compare) | linear CKA and distance correlation (NoPeek) between x and z | 0 | closed form |

`compare` reports `leakage_removed = (before - after) / (before - chance)` for privacy
(1 = reduced to guessing, negative = z leaks more) and `utility_kept = (after - chance) / (before - chance)`
for utility. Both are `null` when `before` is not at least 0.01 above chance.

Reports from different harness configs refuse to compare. Bitwise reproducibility is
guaranteed on the same machine and library versions; across BLAS builds expect agreement
to many decimal places, not bit-for-bit.

### Design docs

- [LLM dataset onboarding](docs/design/llm-onboarding.md) — an LLM reads a raw folder and writes a
  checked spec, manifest and obfuscation plan. Prototype: `openlatent onboard` (`uv sync --extra llm`).
- [Video harness: dataset contract and pipeline](docs/design/video-harness.md) — the first design for a
  dataset-generic video harness; the built version is `research/privacy-obfuscation/privharness`.
- [Maintained repos and verifiable checkpoints](docs/research/maintained-repos.md) — what to build on,
  with pinned checkpoint hashes; re-check with `scripts/repo_health.py`.
