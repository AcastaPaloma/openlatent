# Final deliverables (due December 10, 2026)

OpenLatent · RBC Borealis Let's SOLVE it mentorship program\
Kuan Yi Wang, Abigail Gao, Rachel Wang, Bryan Lin (equal contribution) · University of Waterloo

| Required deliverable | Where it is |
|---|---|
| **One-page written summary** of the final presentation | [`one-pager/summary.pdf`](one-pager/summary.pdf) (LaTeX source: [`one-pager/summary.tex`](one-pager/summary.tex)) |
| **Public code repository** with tests, proofs of concept and project materials | <https://github.com/AcastaPaloma/openlatent>: tests in [Tests](#tests), proofs of concept in [Proofs of concept](#proofs-of-concept), materials in [Additional materials](#additional-materials) |
| **Additional materials** | the final deck ([PDF](presentation/OpenLatent-final-presentation.pdf), [PPTX](presentation/OpenLatent-final-presentation.pptx)), the [talk script](presentation/talk-script-kuan.md), and the reports, film and demos listed below |

## What to hand in

1. Attach `deliverables/one-pager/summary.pdf`.
2. Give the repository link: <https://github.com/AcastaPaloma/openlatent>.
3. Optional attachments: the deck PDF, the Kimodo re-performance write-up
   (`research/privacy-obfuscation/results/rdemo/report/report.pdf`) and the 75-second explainer film
   (`research/privacy-obfuscation/results/kimodo_lab/kimodo_explainer.mp4`).

## Tests

```bash
uv sync --all-groups
scripts/run_all_tests.sh
```

| Suite | Directory | Result on CPU, no data |
|---|---|---|
| OpenLatent scoring harness (splits, scorers, determinism, CLI end to end) | `tests/` | 22 passed |
| Attacker suite and leak certificate (planted leaks, sealed evaluation, ledger freeze, statistics) | `research/adversarial/src/s_suite/tests/` | 56 passed |
| Video harness, Kimodo Identity Lab, web UI | `research/privacy-obfuscation/tests/` | 39 passed, 2 skipped (need Kimodo + SOMA-X) |
| Ilic et al. replication helpers | `replication/selective-privacy/tests/` | skipped without torch |

The same runner executes on every push in GitHub Actions (`.github/workflows/tests.yml`).

## Proofs of concept

| Proof of concept | What it shows | How to run | Needs |
|---|---|---|---|
| Synthetic quickstart | The harness scores three releases of a synthetic cohort: re-ID falls to chance, demographics stay readable, reports are byte-identical | `uv run python scripts/quickstart_demo.py` | nothing (about 5 s) |
| OpenLatent CLI on ChestX-ray14 | Before/after privacy and utility report for any encoder | [README](../README.md#openlatent-scoring-harness) | NIH ChestX-ray14 |
| Attacker suite and certificate | Retrained attacker suite, planted-leak calibration, sealed one-shot evaluation | `research/adversarial/src/s_suite/`; tests above run it on planted leaks | CPU |
| Video privacy harness (`privharness`) | Profile a labelled video dataset, screen obfuscators, attack each with retrained attackers, recommend one; web UI | `cd research/privacy-obfuscation && python -m privharness ui` (see `privharness/__main__.py`) | GPU host for real runs |
| Kimodo Identity Lab | 16 synthetic people with controllable body, style, habit and look; shows which cue leaks | [`kimodo_lab/README.md`](../research/privacy-obfuscation/kimodo_lab/README.md) | GPU, Kimodo |
| **Kimodo re-performance showcase** | Upload a clip and see eight releases side by side, ending with the re-performance | [`rdemo/showcase/README.md`](../research/privacy-obfuscation/rdemo/showcase/README.md): `bash rdemo/demo/run_local.sh showcase.server` | laptop (Apple MPS or CPU), models download once |
| Chest-CT adapters | Adversarial latent adapter on frozen CT-FM features, sealed evaluation | [`CT experiment/`](../CT%20experiment/README.md) | CT-RATE access, GPU |
| Ilic et al. (CVPR 2024) replication | Their action accuracy reproduces; their privacy does not | [`replication/selective-privacy/`](../replication/selective-privacy/README.md) | KTH, GPU |
| Human re-identification study | Lineup trials: can people re-identify through each filter? | [`human_study/README.md`](../research/privacy-obfuscation/human_study/README.md) | browser |
| LLM dataset onboarding (prototype) | An LLM reads a raw dataset folder and writes a checked spec, manifest and obfuscation plan | `uv run --extra llm openlatent onboard <folder> --out <dir>` ([design](../docs/design/llm-onboarding.md)) | Anthropic API key |

## Where each number in the one-pager comes from

| Claim | Number | Evidence in this repository |
|---|---|---|
| Ilic et al. as reported vs our replication | identity 5.46% vs 78.27% (targeted attacker 45.47%); action 88.67 vs 88.33% | `replication/selective-privacy/results/kth.md` |
| Retrained attackers through standard filters | 92–99% identity (chance 4%) | `research/privacy-obfuscation/results/frozen_attackers.md` |
| Frozen vs retrained gap | median 40.6 points over 151 runs | `research/privacy-obfuscation/results/frozen_attackers.md` (top of file) |
| Kimodo re-performance on KTH | identity 99.3 → 5.6% (video), 47.2 → 3.2% (3D joints), action 82.9%*; 1.45× real time | `research/privacy-obfuscation/rdemo/SUMMARY.md`; the * bug is described in `rdemo/JOURNAL.md` (2026-11-25 06:40) |
| Identity Lab | control 3.1% vs 6.25% chance; body 55 → 5%; motion style 42% | `research/privacy-obfuscation/results/kimodo_lab/SUMMARY.md` |
| Chest CT, sealed | linkage 0.353 → 0.126 at full utility; metadata floor 0.042; no arm met the rule | `CT experiment/ct-results-sealed.md`; reproduction and later sealed exams in `CT experiment/ct-status.md` |
| Wearable IMU | claimed under 7%; retrained 83–98%; predicted-label floor 4.2% | `research/SUMMARY.md` (programme 2), `research/adversarial/results_notes/H.md` |
| Chest X-ray | ≈ 0.98 linkage AUC for raw, 4× and defended images; label code 0.709 | `research/SUMMARY.md` (programme 2), `research/adversarial/results_notes/T.md` |

## Additional materials

| Material | Path |
|---|---|
| Final presentation (11 slides) | `deliverables/presentation/OpenLatent-final-presentation.pdf` / `.pptx` |
| Talk script for slides 2–10 | `deliverables/presentation/talk-script-kuan.md` |
| Kimodo re-performance: 4-page plain-language write-up | `research/privacy-obfuscation/results/rdemo/report/report.pdf` |
| Video obfuscation system: architecture and results (1 page) | `docs/results_summary.pdf` |
| Kimodo explainer film (75 s, 3D animation of the nine experiments) | `research/privacy-obfuscation/results/kimodo_lab/kimodo_explainer.mp4` |
| Chest-CT privacy/utility frontier animation | `CT experiment/ct-results.gif` |
| Side-by-side comparison GIFs of every video release | `research/privacy-obfuscation/results/gifs/` |
| Research summary, reading guide, index of every experiment | `research/SUMMARY.md`, `research/READING_GUIDE.md`, `research/EXPERIMENTS.md` |
| Pre-registrations and research journals | `CT experiment/ct-preregistration.md`, `research/*/CHARTER.md`, `research/*/journal/`, `research/privacy-obfuscation/docs/journal.md`, `rdemo/JOURNAL.md`, `kimodo_lab/JOURNAL.md` |
| Independent audits of the headline numbers | `research/fields/AUDIT_findings.md`, `research/fields/AUDIT_results_2.md`, `research/adversarial/AUDIT_findings.md`, `research/adversarial/AUDIT_results.md` |
| Dataset licences and permitted use | `docs/data_licences/WHITELIST.md` |

## Not in the repository

- **Datasets.** No dataset is redistributed. KTH, UCF101 (with the STPrivacy VP attributes) and HMDB51 download
  with `research/privacy-obfuscation/scripts/download_data.sh`; ChestX-ray14 comes from the NIH (see the main
  README); MotionSense, Charades and the other public sets are fetched from their official hosts as described in
  `docs/data_licences/WHITELIST.md`; CT-RATE is gated on Hugging Face.
- **Weights.** Programme 1 and 2 checkpoints and job outputs: Hugging Face
  [`KuanKuanKuan/openlatent-fields`](https://huggingface.co/KuanKuanKuan/openlatent-fields). The chest-CT adapters
  are in a private Hugging Face repository because they are derived from CT-RATE (CC BY-NC-SA 4.0).

## Rebuilding the one-pager

```bash
cd deliverables/one-pager && latexmk -pdf summary.tex && latexmk -c
```

The two figures are the deck's own (slides 7 and 8).
