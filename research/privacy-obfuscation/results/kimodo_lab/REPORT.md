# Kimodo Identity Lab — overnight report (2026-11-17)

Branch `kimodo-synthetic`. Code in `research/privacy-obfuscation/kimodo_lab/`, journal in
`kimodo_lab/JOURNAL.md`, tables in `results/kimodo_lab/SUMMARY.md` (regenerate with `python3 kimodo_lab/collect.py`).
75-second explainer film of the nine experiments: [`kimodo_explainer.mp4`](kimodo_explainer.mp4).

## What exists now

- **Synthetic people with a known identity.** Kimodo generates one canonical skeleton, so identity is added back in
  four switchable channels: **body** (SOMA-X shape + bone lengths), **style** (a manner clause in every Kimodo
  prompt), **habit** (lean, head pitch, arm carriage, swing, tempo applied after generation) and **look** (clothes).
- **Synthetic KTH**: 16 people × KTH's 6 actions × 4 takes, rendered at 120×160 with a fixed metric camera, as
  privharness datasets. Variants where people differ in all / one / no channel (`none` = control).
- **Two rosters**: *strong* (distinctive manners: a stress test) and *subtle* (mild manners, half-strength habits),
  plus a **camera-realism** option (moving textured background, sensor noise, JPEG).
- **Kimodo as an anonymiser** (`resynth.py`): keep only some constraints of the observed motion (path; or path +
  hands) and let Kimodo regenerate the rest on a neutral body.
- **Demo** (`kimodo_lab/demo/`): pick a person and an action, see the clip disguised 8 ways, each attacked by a
  retrained model that names who it thinks it is; switch identity channels off; run Kimodo re-synthesis live.

```bash
cd research/privacy-obfuscation
bash kimodo_lab/demo/fetch.sh               # ~30 MB from the VM (already done on this laptop)
bash kimodo_lab/laptop_setup.sh && . ~/.venvs/kimodo_lab/bin/activate   # durable env (the one used tonight lived in a temp dir)
python -m kimodo_lab.demo.server --kimodo
```

![Identity Lab demo: Ash walking, disguised and attacked](demo.jpg)

## Findings

1. **The benchmark works.** With every channel off, the reference attackers score 3.1% [0, 7.3] on 16 people
   (chance 6.25%); with all on, 99%. Each channel alone is identifiable to a different degree: look 98%, body 34%,
   habit 19% (harness attackers).

2. **A calibrated synthetic roster reproduces real KTH.** The subtle roster gives the same privacy as real KTH on
   stick figures (pose 79 vs 79, pose_canon 89 vs 89, harness screen); adding camera realism brings motion maps
   and blur in line too (motion_down32 70 vs 76, blur8 12 vs 13). The strong roster leaks more and is a stress test.

3. **Canonicalising a skeleton is not enough; its placement leaks.** On people who differ only in body shape, a
   canonical stick figure anchored at the observed pelvis (as the harness's `pose_canon` is) still names them 39%
   of the time; re-anchored and filmed by its own camera, 5% (chance). (Corrected stick drawing; 48% before the
   joint-name fix.) The harness's own attackers agree on the
   calibrated roster: re-anchoring lifts privacy from ~85 to ~95. In the full privharness search on the strong
   roster (fully trained attackers, worst case) the harness **recommends `pose_canon_fixed`**: privacy 83 vs 52 for
   `pose_canon` at equal utility (worst identity 22% [15, 30] vs 51% [41, 60]), ahead of both learned BDQ
   obfuscators (71 and 19). Re-attacked four ways (seeds 1/2: 85.6, 80.0; 24-epoch attackers: 83.3; DINOv2
   fine-tune: 90.0) it holds; the harness's worst-case "certified" figure is privacy 80.0, utility 89.2.
   **On real KTH it does not help.** Full privharness evaluation (fully trained attackers, all protocols) of
   `pose_canon_fixedy` vs the archived `pose_canon`: worst identity within-split 33.6% [27.7, 39.9] vs 30.4%
   [24.6, 36.9]; cross-utility 20.4 vs 21.3; hardest 19.1 vs 17.6; utility 92.0 vs 91.5. No protocol improves.
   The earlier screen edge (91.9 vs 89.2) was noise. So the anchoring leak is real for synthetic people but is not
   what carries identity through KTH's canonical stick figures; camera zoom and stature spread were tested as
   explanations and rejected, and so was camera height/tilt (synthetic gap still ~8 points). **Keep `pose_canon` as is**; the re-anchored
   modes stay opt-in, for fixed-geometry cameras where stature is readable from placement.

4. **Manner of moving survives every skeleton disguise.** When people differ only in Kimodo style, stick figures
   still name them 40% of the time (subtle manners: 25%); canonicalisation cannot touch it.

5. **Kimodo re-synthesis removes identity, and every constraint kept is a channel.** Regenerating each clip from
   its walking path alone drops identity from 99% to 10% (harness) / 6% (small CNN), with action at 85-89%. But
   the true action was given as text, so that utility is an upper bound until an action recogniser sits in front.
   Keeping both hands every half second brings identity back to 40-50%.

6. **KTH's scene confound, isolated.** Removing the person works on synthetic people (privacy 79-90) but not on
   KTH (14), because KTH's people were each filmed in their own backgrounds. Blur and pixelation protect nothing
   while clothing differs (privacy 0-12).

## Open-set motions: filters on 3D traces vs on video (added after the night, on request)

1,920 Kimodo motions: 24 people (calibrated subtle roster) x 40 diverse prompts (cartwheel, push-ups, salsa,
crawling, golf, sweeping...) x 2 takes. The same motions were disguised two ways: filters on the 3D joint traces
(attacked by a temporal CNN) and disguises on rendered video (attacked by the small 3D CNN). Identity chance 4.2%,
prompt chance 2.5%; n_test 960; "unseen" = identity on prompts never seen in training. TMR = Kimodo's pretrained
text->motion retrieval among the 40 prompts (zero-shot, no training on disguised data).

| level | disguise | identity | identity (unseen prompts) | prompt (retrained) | TMR R@1 |
|---|---|---:|---:|---:|---:|
| traces | raw 3D joints | 97.5 | 94.6 | 86.8 | 79.4 |
| traces | **canonical retarget** | **16.4** | **10.1** | **87.1** | **82.5** |
| traces | temporal smoothing | 97.1 | 88.6 | 85.9 | 67.7 |
| traces | 3 cm joint noise | 92.6 | 84.9 | 86.5 | 23.4 |
| traces | 6 end-effectors | 61.9 | 45.4 | 86.8 | – |
| traces | path only | 5.8 | 6.7 | 59.1 | – |
| traces | canonical + smooth + end-effectors | 14.5 | 8.5 | 85.8 | – |
| video | raw | 97.7 | | 49.1 | |
| video | blur σ8 | 95.7 | | 21.8 | |
| video | pixelate ×8 | 97.3 | | 50.4 | |
| video | motion map | 39.3 | | 63.3 | |
| video | silhouette (oracle) | 48.7 | | 70.5 | |
| video | stick figure (true body) | 21.8 | | 70.1 | |
| video | **canonical stick (oracle, own camera)** | **6.2** | | **73.5** | |
| video | canonical stick on the true hips | 20.3 | | 69.8 | |

- Identity in raw 3D motion does not depend on the movement: 94.6% on prompts the attacker never saw.
- **Neutralising the body is what works, at either level.** Canonical retargeting removes ~85% of trace leakage
  at no utility cost (zero-shot retrieval even improves, since TMR was trained on the canonical skeleton). Drawn
  as 2D video at low resolution, the canonical stick also loses most of the remaining manner: identity at chance.
- Smoothing and noise barely help privacy; noise wrecks zero-shot utility (TMR 79 -> 23) while a retrained
  classifier hardly notices (86.5). Which utility you measure decides whether noise looks free.
- The path alone carries no identity yet separates 59% of the prompts.
- The anchoring leak reappears on open-set motions (canonical stick on true hips 20.3 vs own camera 6.2).
- **With a real 2D keypoint detector (privharness screen on the same open-set video), the plain stick figure is
  the best deployable disguise: privacy 92.7 at 79.4% utility.** (Screen probes are weak: fully trained attackers
  give the plain stick privacy 65.2, see the next section. It is still the harness's pick.) The KTH-tuned 2D canonical stick (`pose_canon`)
  keeps that privacy (92.0) but halves utility (42.6); re-anchored versions reach 95.6-96.8 privacy at 38-39
  utility. Fixed on-screen limb lengths erase foreshortening, so crawling, push-ups, cartwheels and lying poses get
  distorted: 2D canonicalisation does not generalise beyond upright actions. Canonicalise in 3D (as the oracle
  sticks do) or keep the plain stick figure. Other harness rows: motion_down32 86.6 / 46.6, personbox_black
  94.4 / 32.8, blur8 15.2 / 28.1, down64 92.0 / 6.2.
- 2D video genuinely loses movement detail: even the harness's video models reach 60.9% prompt accuracy on raw
  video, against 86.8% on the 3D traces of the same motions.
- Caveats: the two levels use different attackers (temporal CNN on 3D joints vs a small video CNN at 60x80), so
  compare disguises within a level, and across levels only by direction. The canonical sticks are oracles (true 3D
  joints): on real footage they need accurate 3D pose, which is where KTH's 2D pose_canon falls short.

## Learned obfuscators on the calibrated rosters (pipeline13, added on request)

Before this, learned methods had run on Kimodo once (strong roster: bdq_down32 18.9, bdq_down64 71.1) and learned
masks never. Fully trained privharness evaluations (one seed each; `eval/*/result.json` in `subtlereal_full/`
and `open_full/`), privacy = 100 x (1 - worst-attacker leakage), utility = action top-1 (raw in brackets):

| candidate | 6 actions, subtle + realism: privacy / utility | 40 open prompts: privacy / utility | real KTH (archived): identity / action |
|---|---:|---:|---:|
| raw | 0 / 89.6 | 0 / 71.6 | 99.5 / 97.5 |
| pose (plain stick) | 31.1 / 86.5 | **65.2 / 71.9** | 53.4 / 97.8 |
| motion_down32 (fixed) | 36.7 / 83.3 | 68.3 / 41.0 | 63.4 / 93.6 |
| bdq_down32 (learned pool) | **85.6 / 76.0** | 70.2 / 41.6 | 40.0 / 91.9 |
| bdq_down64 (learned pool) | 94.4 / 50.0 | 98.4 / 10.9 | 11.4 / 80.9 |
| taskmask_k25 (DINOv2 mask, alpha 1) | 81.1 / 69.8 | 55.4 / 31.5 | 96.7 / 94.8 |

Harness recommendation: bdq_down32 on the 6 actions, pose on the open prompts (single-seed evaluations, no
robustness re-runs, so not "certified").

- **On KTH's six actions the learned methods work better on synthetic people than on KTH.** bdq_down32 leaves 14%
  of the raw identity signal here vs 38% on KTH, for 81% utility retention. The hypothesis that manner of moving
  would make learned pooling leak more was wrong for this action set.
- **The task mask is not broken; KTH's backgrounds are.** It fails on KTH (identity 97%) but reaches privacy 81 on
  synthetic people who share backgrounds: any kept 25% of a KTH frame includes the person's own scene. Same
  confound as finding 6, now in a learned method.
- **On diverse movement no learned method beats the plain stick figure.** bdq_down32 matches the fixed motion map
  (70 / 42 vs 68 / 41: the adversarial training adds nothing) and both lose 43% of the utility the stick figure
  keeps in full. The task mask is worst (55 / 32): to keep a cartwheel it keeps the person. bdq_down64 collapses to
  just above the training's 10% utility floor.
- Temporal attackers drive the residual leak on the open prompts (bdq_down32: frame ResNet 9-23%, R3D 27-36%):
  manner of moving does survive learned pooling once movements are diverse.
- The plain stick leaks more on the 6 actions (privacy 31) than on the open prompts (65): with six actions repeated
  over takes the attacker learns each gait; on unseen actions both sets sit at ~36% identity.

## Mistakes caught during the night

- LLM2Vec applies Llama-3's chat template only when `config._name_or_path` is the exact meta-llama id; the setup
  first rewrote it. Caught and verified before any motion was generated.
- Two canonical-stick leaks were mine before they were findings: the canonical figure was first placed on the
  true hips, then filmed by the camera that follows the true body. Both fixed (`canon_v2`), results recomputed.
- The joint-name list carried a leading 'Root' that the skinned skeleton does not have, so every stick figure in
  the small-CNN experiments connected joints shifted by one (thighs from the spine). Placement comparisons used the
  same drawing on both sides; the stick cells are being re-attacked with corrected drawings
  (`results/kimodo_lab/attack_results_fixnames.json` once done). Harness numbers were never affected.
- A follow-up job's wait pattern never matched, so it started early; stopped within a minute, before it wrote
  results. Two harness screens ran out of GPU memory from too many concurrent jobs; requeued.

## Limits

- 16 synthetic people, one action set; identity is only what was built in (no faces, clothing texture, context).
- Small-CNN numbers are one attacker family and one seed (±5-7 points between equivalent runs at n=96); the
  privharness numbers are the reference.
- Kimodo's jog/run boundary is fuzzy, like KTH's.

## Compute and storage

- VM `the A100 VM` (A100 40 GB). The overnight work finished by 15:01 VM time; the open-set experiment
  by 18:38. The VM is idle now. A larger calibrated
  benchmark ("v2": 24 people x 6 takes, n_test 288) was started, then paused on request after its motions were
  generated and two of six variants rendered; resume with `bash kimodo_lab/pipeline11.sh` on the VM, or drop it. **Terminate the instance from the Lambda dashboard when done**
  (shutting down from inside may keep billing). ~20% of its disk used (datasets 2.2 GB each, Llama weights 16 GB).
- Laptop: `~/.cache/huggingface` +1.9 GB (SOMA-X assets, Kimodo checkpoint); scratchpad venv + clones ~2.7 GB
  (temporary); demo data 29 MB; results 5 MB. The 16 GB Llama weights were only ever on the VM.
