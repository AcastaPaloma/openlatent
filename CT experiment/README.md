# CT experiment

Chest-CT obfuscation against cross-visit patient linkage (CT-RATE, frozen CT-FM encoder). Led by Abigail Gao.

Start with `ct-status.md` (where things stand, in plain terms), then:

- `ct-preregistration.md`, `ct-results-dev.md`, `ct-results-sealed.md`: plan, development results, first held-out report (the one in the final presentation).
- `ct-results-sealed2.md`, `ct-results-sealed3.md`: a fresh exam on 538 never-used patients and a confirmation on the original 169, each with its plan frozen first (`vm_run/FROZEN2.txt`, `vm_run/FROZEN3.txt`).
- `code_and_results/`: first-round training and evaluation scripts, run configs, per-run result JSONs (`runs/` development, `sealed/` held-out), `sealed_summary.csv`, freeze records and scan manifests.
- `vm_run/`: the 8×A100 reproduction: feature extraction, training queue, adapter export and loader (`load_adapter.py`, `verify_export.py`), result JSONs (`results_vm/`) and the journal of every hypothesis, rejection and fix (`journal.md`).
- `ct-results.gif`: the sealed privacy/utility frontier, animated.

Not included: CT-RATE volumes, extracted features, metadata and labels, latent `.npz` files and adapter weights (gated, licence-restricted dataset; regenerate with the scripts and your own Hugging Face access).

Claims: reduced measured linkage against the attacks tested. The latents are not anonymous.
