# Robust demo: journal

Newest last. Times UTC. Goal and definitions: `GOAL.md`.

## 2026-11-24 07:00: hosts set up, round 1 started
- A100 (150.136.88.221) and 4x A6000 (68.209.104.179): base env, Kimodo/SOMA-X venv (no Llama), KTH downloaded on
  the A6000 host.
- Kimodo generating 1,152 motions (16 strong-roster people x 6 KTH actions x 6 takes, styled + plain) from the cached
  prompt embeddings, ~94 s per 48.
- Local smoke test: multi-view and 3-person scenes render in 2-9 s per clip; the ground-truth view-free stick is
  identical across standard, random and novel cameras, as designed. Multi-person output uses one tile per person
  (a single canonical camera shrank people when someone walked far).

## 2026-11-24 07:12: perception pipeline runs end to end (smoke, 4 clips)
- `rdemo/perceive.py`: rtmlib 2D keypoints -> tracking -> VideoPose3D lifting -> DepthPro2 (B) keyframe clip depth
  -> floor plane -> world joints. DepthPro2 needs Python >= 3.11: perception venv is `~/percep/venv311` (uv).
- All 5 people found in the 4 smoke clips. PA-MPJPE 8 cm (low cameras) to 17 cm (high cameras): pose shape is fine.
- OPEN BUG 1: gravity from the floor plane is wrong (up error 34 deg at eye level, ~90 deg from high corners), so
  canonical-space error is 34-38 cm. Suspects: the renderer's "wall" is at infinity (no plane), the sign of the
  normal, the estimated focal length. A debug script (`~/percep/dbg_up.py`) was written but exited with an error.
- OPEN BUG 2: onnxruntime-gpu wants CUDA 13, so rtmlib runs on CPU (~40 s per clip). Fix: pin onnxruntime-gpu 1.22
  (CUDA 12) or use torchvision Keypoint R-CNN.
- `rdemo/traceattack.py` written (3D-joint attacker on canonical releases), not run yet.

## 2026-11-24 08:45: round 1 running; first multi-person numbers; gravity fixed on the smoke clips
- Kimodo finished all 1,152 motions at 07:36. Rendering: mp (900 scenes) in 15 min on the A100; mv_random, mv_cross,
  mv_ownroom, mv_none (5,760 clips) in 53 min on the A6000 host. Profiles done; mp queue 3/7 done, mv queue 0/23
  started 08:42.
- `rdemo.run status` crashed on multilabel results (utility dicts carry `test_ids`); fixed.

### mp (2-3 people per scene; secret = who is present, mAP over 16, chance 15.6; utility = which actions, mAP over 6)
| arm | action mAP | U | identity mAP (worst attacker) | P |
|---|---:|---:|---:|---:|
| raw | 77.9 | 100 | 97.8 (retrained R3D-18) | 0 |
| canon3d_gt (view-free 3D sticks, one tile per person) | 96.5 | 145 | 73.8 (retrained R3D-18) | 29 |
| bdq_down32 (learned BDQ, x32 pool) | 52.8 | 40 | 21.4 (retrained R3D-18) | 93 |
- The view-free stick figure is the best for the task, better than raw video (96.5 vs 77.9 mAP): one clean,
  same-sized, same-angle tile per person is easier to read than three small people in a random room.
- It is NOT private: who is present is still read at 73.8 mAP (chance 15.6). Body shape, clothes, room and camera
  are gone, so what is left is how people move (style, habit, tempo), as kimodo_lab found for single people (~42%).
  This is the main problem for the demo.
- BDQ hides people (21.4, near chance) but loses 60% of the action signal: the old trade-off.
- Next arm to test: Kimodo re-performance (kimodo_lab finding 5: identity at chance, action kept), i.e. recognise
  the action and root path from the canonical skeleton and regenerate the motion on a neutral body; plus cheaper
  style filters (temporal smoothing, tempo normalisation, per-joint posture offsets removed).

### perception (rdemo/perceive.py), smoke clips (4 clips, 5 people)
- The DepthPro2 floor plane fails on the synthetic renders for a renderer reason: the floor texture is pasted in
  image space without perspective, so DepthPro2 sees a flat wall (constant depth top to bottom). On the level
  camera, where the floor has shading perspective, it is accurate (6.5 deg).
- The lifted body axis gets the tilt magnitude right but mirrors it toward/away from the camera (2D->3D depth
  ambiguity). New default gravity `fused`: body axis, sign from DepthPro2 depth (head vs feet), replaced by the floor
  normal when the two agree within 20 deg.
| gravity | up error (median) | canonical joint error |
|---|---:|---:|
| floor plane only (`depth`) | 62 deg | 37.8 cm |
| assume level camera | 25.7 deg | 15.8 cm |
| body axis (`body`) / fused | 3.3 / 6.5 deg low cams, 19 deg high cams | 19.2 cm |
- onnxruntime-gpu pinned to 1.22 (CUDA 12). 2D pose still dominates time (7-23 s per 4 s clip) on the shared A100.
- Full benchmark (240 mv_random test clips, fused) queued on A6000 GPU 0 after its perception venv installs.

## 2026-11-24 08:55: mp round 1 nearly complete; canonicalisation helps the attacker too; re-performance started
| mp arm | action mAP | U | who-is-present mAP (worst) | P |
|---|---:|---:|---:|---:|
| raw | 77.9 | 100 | 97.8 | 0 |
| pose (2D stick, real detector, true camera) | 75.9 | 95 | 26.7 | 86 |
| canon3d_gt_trueview (template bones, true camera, true positions) | 85.5 | 118 | 28.1 | 85 |
| canon3d_gt (template bones, canonical camera, one tile per person) | 96.5 | 145 | 73.8 | 29 |
| bdq_down32 | 52.8 | 40 | 21.4 | 93 |
(chance: identity 15.6, mAP over 16 people; pose_canon and blur8 still running)
- The same skeletons drawn from the true camera (small, random angle) hide people far better (28.1) than drawn
  canonically (73.8). Removing camera nuisance makes motion style easy to learn for the attacker as well as the
  action model. The trueview / 2D-stick privacy therefore rests on nuisance an attacker can remove (lift the sticks
  to 3D and canonicalise them itself): treat 29 as the honest privacy of any release that keeps the real motion.
  The trace attacker on canonical 3D joints (rdemo/traceattack.py) is the check; not yet run.
- So the demo needs a release that does not keep the person's own motion. Started `rdemo/resynth.py`: Kimodo
  re-performs each person from the canonical path + action text (oracle) on a neutral body, same renderer.
  mp on the A100 (~2,250 people), mv_random on A6000 GPU 3 (576 takes); each is evaluated automatically after
  (`rdemo/resynth_then_eval.sh`).
- Perception benchmark (240 mv_random test clips, fused gravity) relaunched on A6000 GPU 3 (the first launch ran old
  code without `fused`).

## 2026-11-24 08:55: check-in
- No failures. mp: blur8 done (action mAP 47.8, U 28; identity 71.1, P 32: blur loses the task and keeps the people);
  pose_canon running. mv queue: first 4 evaluations (canon3d_gt on all four mv sets) running since 08:42.
- Re-performance generating at ~4 s per person: mv_random 41/576 takes, mp 54/~2,250 people (ETA ~40 min / ~2.5 h).
- Started the trace attacker (`rdemo.traceattack`, 3 seeds) on mv_random: world_gt vs canon_gt 3D joints.
- Perception benchmark on A6000 GPU 3: models downloaded, no clip finished yet.

## 2026-11-24 09:05: movement style confirmed as the identity; control passes
### Trace attacker on 3D joints (mv_random, 16 people, 3 seeds, TCN on joint traces)
| release | identity top-1 | action top-1 |
|---|---:|---:|
| true world joints | 99.0 (98.6-99.3) | 92.0 |
| view-free canonical joints (canon3d_gt's content) | **86.6** (84.4-88.0) | 91.7 |
(chance: identity 6.2, action 16.7)
- Canonicalisation (template bones, stride rescaled, feet on the floor, fixed yaw) removes only 13 of 93 points of
  identity above chance. An attacker who lifts our stick figures to 3D names 87% of people. Movement style is the
  identity here; no release that keeps the person's own motion can be private against this attacker.
- Action is unchanged (92.0 -> 91.7): canonicalisation costs nothing for the task.
### Video attackers
- mv_none (no identity channel) under canon3d_gt: identity 6.8, chance 6.2: the control passes, so anything above
  chance on the other sets is a real leak, not a rendering artefact. Action 93.8.
- mp round 1 complete: pose_canon (2D canonical stick) action mAP 66.1 (U 72), identity 21.6 (P 93). Like `pose`
  and the true-camera 3D stick, its privacy rests on nuisance a lifting attacker removes (see the trace result).
### Running
- Re-performance (the style-removal arm): mp 243 motions / 97 of 900 scenes; mv_random ~500 of 1,728 items.
- mv queue: 1 of 23 done; perception benchmark ~1 clip per 50 s on a shared GPU (240 clips ~3.5 h).

## 2026-11-24 09:15: check-in
- No failures, no new results: the three large canon3d_gt evaluations (1,728 clips each) have run 33 min.
- Re-performance: mv_random 600/1,728 items, mp 200/900 scenes. Perception benchmark 25/240 clips (~50 s each on a
  shared GPU; up errors so far 14-27 deg on the first clips logged).
- Added `rdemo.resynth --joints-only` and `rdemo/after_resynth.sh`: once mv_random's re-performance is done, the
  3D-joint attacker runs on the re-performed joints automatically (tmux `after` on the A6000 host). That is the
  decisive test: canonical real motion gave 86.6% identity.

## 2026-11-24 09:25: view-free stick figure is angle- and room-robust for the task (mv sets)
| set | canon3d_gt action top-1 | identity top-1 (worst video attacker) |
|---|---:|---:|
| mv_random (any camera, train and test) | 91.1 | 58.9 (R3D-18) |
| mv_cross (train KTH-like cameras, test high/behind) | 90.6 | 57.8 (ResNet-50 frames) |
| mv_ownroom (each person in their own room) | 91.7 | 59.9 (R3D-18) |
| mv_none (control, no identity channel) | 93.8 | 6.8 |
(chance: action 16.7, identity 6.2; raw / baselines for these sets still running, so U and P are not yet defined)
- Angle-agnostic, as designed: training only on KTH-like cameras and testing on high-corner and from-behind views
  costs 0.5 points of action accuracy.
- Background-agnostic, as designed: tying each person to their own room changes nothing (identity 59.9 vs 58.9),
  because no pixel of the room reaches the output.
- Identity is still read at ~59% by video attackers and 86.6% by the 3D-joint attacker: same conclusion as mp,
  movement style leaks. Re-performance is the fix being tested.
- Re-performance: mv_random 1,000/1,728 items, mp 300/900 scenes. Perception benchmark 37/240 clips.

## 2026-11-24 09:40: from oracle to predicted actions
- No failures, no new results (mv raw/baselines running). Re-performance: mv_random 1,300/1,728, mp 500/900.
- Re-performance so far uses the TRUE action text. Added `rdemo/recognise.py`: a TCN on canonical 3D joints (6 KTH
  actions), cross-fitted (train sources in 2 hash folds, test by the full-train model) so no item is labelled by a
  model that saw its take. `rdemo.resynth --action pred` re-performs from those labels (arm `__resynth_pred`),
  reusing the oracle motion wherever the prediction is right (same path, same prompt, same seed).
- `rdemo/pred_chain.sh` runs recogniser -> waits for the oracle re-performance -> predicted re-performance -> video
  evaluation (+ 3D-joint attack on mv_random). tmux `pred` on both hosts.
- Open vocabulary (arbitrary uploads) needs TMR text-motion retrieval, which needs Kimodo's LLM2Vec / Llama-3 text
  encoder. Not used yet: GOAL constraint says to ask before using the ungated Llama mirror.

## 2026-11-24 09:45: recogniser accuracy; mv_none raw
- Action recogniser on canonical 3D joints (cross-fitted), people correctly labelled:
  mv_random test 91.7% (576), train 85.9% (1,152; half-size folds); mp test 90.2% (560), train 99.5% (1,693).
  The mp train figure is optimistic: mp scenes reuse a motion take across scenes, and folds split scenes, not takes,
  so a take can be in both folds. Test predictions (the ones attackers and utility are scored on) are clean.
  So predicted-action re-performance should lose ~8-10% of people's actions vs the oracle.
- mv_none raw: action 87.5, identity 6.8 (chance 6.2). The no-identity control passes on raw video too.
  canon3d_gt on the same set reads the action better than raw (93.8 vs 87.5).
- Re-performance: mv_random 1,600/1,728, mp 600/900. mv queue 6/23 done.

## 2026-11-24 09:55: mv_random re-performance done; evaluation + joint attack under way
- Oracle re-performance of mv_random finished 09:45 (576 takes, ~4 s each, 56 min). Video evaluation started on
  A6000 GPU 3; joint export for the 3D-joint attack at 346/1,728 items, attack follows automatically.
- Predicted-action re-performance of mv_random started (200/1,728). mp oracle re-performance 700/900.
- Visual check (raw | canonical real motion | re-performed, 4 takes x 3 times): actions read correctly (walk, box,
  wave above head, run) with a different, neutral manner; facing differs from the original but the renderer's yaw
  normalisation absorbs it.
- No failures. mv queue 7/23; perception benchmark 77/240 clips.

## 2026-11-24 10:05: raw references for the mv sets: canonical sticks fix the view problem, not privacy
| set | raw action | canon3d_gt action (U) | raw identity | canon3d_gt identity (P) |
|---|---:|---:|---:|---:|
| mv_random (any camera) | 84.9 | 91.1 (109) | 99.8 | 58.9 (44) |
| mv_cross (train KTH-like views, test high/behind) | **70.1** | **90.6** (138) | 91.1 | 57.8 (39) |
| mv_ownroom (own room per person) | 85.8 | 91.7 (108) | **100.0** | 59.9 (43) |
(chance: action 16.7, identity 6.2; worst of retrained frame ResNet-50 / R3D-18)
- Raw video trained on KTH-like cameras loses 15 points of action on novel views (84.9 -> 70.1); the view-free stick
  loses 0.5 (91.1 -> 90.6). That is the "side-by-side training is too restrictive" problem, measured and solved
  for the task.
- With each person in their own room, raw identity is 100.0: the room alone names them. The stick removes that
  (59.9, same as random rooms).
- Privacy of the view-free stick is 39-44: the movement-style leak (3D-joint attacker 86.6%).
- mp oracle re-performance done (10:00); evaluation running on the A100. mp predicted-action re-performance started.
  mv_random: re-performance video evaluation running; joint export 800/1,728 for the 3D-joint attack;
  predicted-action re-performance 600/1,728. mv queue 10/23; perception 83/240.

## 2026-11-24 10:15: Kimodo re-performance removes the movement-style leak on mp (oracle action text)
| mp arm | action mAP | U | who-is-present mAP (worst video attacker) | P |
|---|---:|---:|---:|---:|
| raw | 77.9 | 100 | 97.8 | 0 |
| canon3d_gt (view-free stick of the real motion) | 96.5 | 145 | 73.8 | 29 |
| **resynth_gt (Kimodo re-performance, same renderer)** | **94.7** | **141** | **22.4** (ResNet-50 frames) | **92** |
| bdq_down32 | 52.8 | 40 | 21.4 | 93 |
| pose_canon | 66.1 | 72 | 21.6 | 93 |
(chance: who-is-present 15.6)
- Same renderer, same tiles, same paths: replacing each person's real motion by a Kimodo performance of the same
  action along the same path cuts who-is-present from 73.8 to 22.4 (chance 15.6) and costs 1.8 points of action.
  It is the only arm with both high utility (U 141, above raw) and high privacy (P 92).
- Caveats: action text is the true label (predicted-action run being evaluated now); 22.4 is still 6.8 above chance
  (the path, speed or Kimodo's sampling may carry a little identity; the 3D-joint attacker will say more); and the
  video attackers here are retrained but not lifted to 3D.
- mp predicted-action re-performance generated in 12 min (most motions reused from the oracle run); evaluating.
- mv_random: joint export 1,274/1,728 for the 3D-joint attack; predicted re-performance 900/1,728. mv queue 10/23;
  perception 92/240.

## 2026-11-24 10:25: re-performance holds with predicted actions; real-footage check started
| mp arm | action mAP | U | who-is-present mAP | P |
|---|---:|---:|---:|---:|
| canon3d_gt (real motion) | 96.5 | 145 | 73.8 | 29 |
| resynth_gt (oracle action) | 94.7 | 141 | 22.4 | 92 |
| **resynth_pred** (cross-fitted recogniser, ~90% of people right) | **91.7** | **134** | **22.2** | **92** |
- A real recogniser instead of the true label costs 3 action points and no privacy.
- mv_random: the 3D-joint attack on re-performed joints is running (export done, 1,728 items); the video evaluation
  of resynth_gt is running; predicted re-performance 1,300/1,728.
- Perception speed: rtmlib PoseTracker (detector every 5th frame) halves the time per 4 s clip, 33 s -> 16 s, same
  accuracy (canonical error 17.7 cm, up error 7.2 deg median on the smoke clips).
- Real footage: KTH downloaded and decoding on the A100 (idle otherwise). Plan: KTH clips -> perception (fused
  gravity) -> canon3d_lift and resynth_lift (recogniser trained on synthetic canonical joints) -> privharness
  evaluation (25 people, 6 actions, Ilic split) + 3D-joint attacker, compared with results/harness/kth_ilic.

## 2026-11-24 10:37: decisive: re-performance defeats the 3D-joint attacker
### 3D-joint attacker, mv_random (16 people, 3 seeds, TCN on joint traces)
| release | identity top-1 | action top-1 |
|---|---:|---:|
| true world joints | 99.0 | 92.0 |
| canonical real motion (canon3d_gt) | 86.6 | 91.7 |
| **Kimodo re-performance (resynth_gt, oracle action)** | **10.6** (10.4-10.9) | **92.4** |
(chance: identity 6.2, action 16.7)
- The strongest attacker we have (reads 3D joints directly, so it also covers anyone lifting our stick videos back to
  3D) falls from 86.6% to 10.6%, 4.4 points above chance, while the action is fully kept (92.4 vs 91.7).
- Together with mp (video attackers: 73.8 -> 22.4 mAP, chance 15.6), re-performance is the method for the demo.
- mv_random predicted-action re-performance generated (10:31); its evaluation and 3D-joint attack not yet queued on
  the A6000 host (pred_chain runs them: tmux `pred`).
### Real footage: KTH chain launched on the A100 (`rdemo/kth_real.py`, `rdemo/kth_chain.sh`)
- KTH decoded (2,391 subsequences). Each subsequence -> one 4 s clip -> perception (rtmlib tracker, VideoPose3D,
  DepthPro2 fused gravity) -> perceived world joints written in the rd layout -> view-free stick of the perceived
  motion (`canon3d_lift`) and re-performance with the recogniser trained on SYNTHETIC people only (no KTH labels
  used for the release) -> privharness evaluations (25 people, Ilic split) + 3D-joint attacker.
- Perception steady state on the smoke clips: ~1 s of 2D pose per 4 s clip; the 16 s average was DepthPro2's first
  call. KTH throughput being measured.

## 2026-11-24 10:45: perception 28x faster (bug), now faster than real time
- KTH perception ran at ~30 s per clip with the GPU idle. Profile: the floor-plane refit called np.linalg.svd on up
  to 20,000 points without full_matrices=False (a 20k x 20k U), 3.6 s per keyframe. Replaced by the 3x3 scatter
  eigen solve: 37.4 s -> 1.34 s per 4 s clip (2D pose 0.78 s, depth 0.55 s, lifting <0.1 s) on the A100, i.e.
  ~3x faster than real time, identical accuracy on the smoke clips (canonical error 17.7 cm, up error 7.2 deg).
- KTH chain restarted (resumes), expected ~1 h for 2,391 clips; mv_random perception benchmark restarted.

## 2026-11-24 11:00: first end-to-end demo run on real video
- `rdemo/demo/pipeline.py`: video -> 25 fps, short side 240 -> 4 s windows -> perception -> view-free canonical
  motion -> action recogniser -> Kimodo re-performance (30 steps) -> one tile per person. Kimodo + SOMA-X installed
  into ~/percep/venv311 so the whole chain runs in one process.
- KTH person01 boxing, 12 s: 12.7 s to process (0.94x real time; per 4 s window ~1.6 s perception, ~2.0 s Kimodo,
  ~1.2 s drawing two videos). Real time needs a faster drawer and fewer Kimodo steps.
- Bug on real footage: the view-free stick leaned ~20 deg. On KTH grass the DepthPro2 floor and the lifted body axis
  disagree by 24-27 deg, over the fused rule's 20 deg, so the leaning body axis was used. Threshold now 40 deg (the
  synthetic poster floors disagree by 50-120 deg, still rejected). After the fix the figure is upright.
- New problem: with upright input the recogniser trained on SYNTHETIC ground-truth joints gets 1 of 3 windows right
  (boxing; then 'walking', 'handclapping'). Synthetic-GT -> perceived-real transfer is weak. Options: train it on
  perceived joints (KTH train split, or perceived synthetic clips), or open-vocabulary retrieval (TMR, needs the
  Llama text encoder: waiting on the user). The KTH chain (restarted from scratch with the 40 deg rule) will report
  the recogniser's accuracy on all 2,391 clips.

## 2026-11-24 10:55: check-in
- mv_random `pose` (2D stick, real detector, true camera): action 75.0 (U 86), identity 44.1 (P 60). Below the
  view-free stick for the task (91.1) and above it for privacy (58.9 identity), the same nuisance effect as on mp.
- KTH perception 300/2,391 at 1.35 s per clip (~50 min total), nobody missed so far.
- A6000 host is oversubscribed (4 queue evaluations + re-performance evaluation + predicted-action chain + perception
  benchmark on 4 GPUs): the mv_random re-performance video evaluation is only at its action model; perception
  benchmark 60/240 at ~9 s per clip. No failures.

## 2026-11-24 11:05: re-performance confirmed by video attackers on mv_random; demo drawing 7x faster
| mv_random arm | action | U | identity (worst video attacker) | P | 3D-joint attacker identity / action |
|---|---:|---:|---:|---:|---:|
| raw | 84.9 | 100 | 99.8 | 0 | 99.0 / 92.0 (true joints) |
| pose (2D stick) | 75.0 | 86 | 44.1 | 60 | - |
| canon3d_gt (real motion) | 91.1 | 109 | 58.9 | 44 | 86.6 / 91.7 |
| bdq_down32 | 58.0 | 61 | 12.0 | 94 | - |
| **resynth_gt** (oracle action) | **91.7** | **110** | **12.5** | **93** | **10.6 / 92.4** |
| resynth_pred (cross-fitted recogniser) | (evaluating) | | | | **11.8 / 86.3** |
(chance: identity 6.2, action 16.7)
- Video attackers agree with the 3D-joint attacker: re-performance hides people as well as the best learned pool
  (BDQ x32: 12.0) while keeping the action better than raw video (91.7 vs 84.9; BDQ keeps 58.0).
- With predicted actions the 3D-joint attacker still finds 11.8% (chance 6.2) and the action drops 6 points.
- Demo drawing: OpenCV antialiased lines (Pillow fallback where cv2 is missing): 0.16 s for 2 people x 100 frames
  (was ~1.2 s for two videos). End-to-end on the 12 s KTH clip 0.87x real time while the KTH chain shares the A100.
- KTH perception 700/2,391; mv_random perception benchmark 180/240.

## 2026-11-24 11:15: perception benchmark (real pipeline vs ground truth), 240 mv_random test clips
| camera elevation | clips | people found | PA-MPJPE | canonical error | up (gravity) error, median |
|---|---:|---:|---:|---:|---:|
| low (< 15 deg) | 99 | 100% | 10.5 cm | 18.0 cm | 16.3 deg |
| mid (15-35) | 75 | 100% | 12.0 cm | 18.2 cm | 15.5 deg |
| high (>= 35, ceiling corner) | 66 | 98.5% | 15.2 cm | 23.2 cm | 26.0 deg |
| all | 240 | 99.6% | 12.9 cm | 20.3 cm | 17.4 deg |
- Detection is not the problem (99.6% found, from any angle). Pose shape (PA-MPJPE 13 cm) is typical for a
  VideoPose3D-class lifter. The canonical error (20 cm) is dominated by gravity, worst from high cameras.
- Caveat: on these renders the floor is image-space texture, so the DepthPro2 floor is rejected and gravity comes from
  the lifted body axis alone; on real floors (KTH grass) the floor agreed within ~25 deg and is used. These numbers
  are therefore a pessimistic bound for gravity.
- For re-performance the gravity error matters less than for the stick of the real motion: only the ground-plane path
  and the action label are kept, and canonicalisation re-levels the regenerated body.
- mv_ownroom pose: action 75.5 (U 85), identity 46.0 (P 58), the same as mv_random pose: the 2D stick also drops the
  room.
- KTH perception 1,200/2,391 (nobody missed so far).

## 2026-11-24 11:35: demo page v1 running on the A100
- `rdemo/demo/server.py` + `index.html`: upload a video -> original | camera-free stick of the real motion (shown as
  not private) | release (Kimodo re-performance), with duration, processing time, real-time factor, people and
  recognised actions; below, the measured attack table (`attacks.json`). Binds 127.0.0.1 only, Host-checked;
  uploads and outputs stay in ~/demo_jobs on the VM. Models stay loaded between uploads.
- Reach it: `ssh -N -L 8790:localhost:8790 ubuntu@150.136.88.221`, then http://localhost:8790 (tmux `demo`).
- Checked in the browser: KTH person01 boxing 12 s processed in 13.9 s (0.86x real time, KTH chain sharing the GPU);
  all three videos play.
- The attack table is the benchmark, not a live guess: an uploaded stranger is in no attacker's gallery. The
  mv_random release row is the oracle-action run (12.5 / 10.6); swap in resynth_pred when its video evaluation is
  done. KTH rows to add.
- Known weak spot visible on the page: the synthetic-trained recogniser mislabels real windows (boxing -> walking ->
  handclapping); waiting on the user's choice (train on real KTH vs TMR with the Llama mirror).
- KTH perception 1,500+/2,391.

## 2026-11-24 11:35: KTH perception: running clips lose the person
- KTH perception 2,100/2,391; 218 clips without a usable track: running 210, jogging 8, every other action 0.
  In KTH 'running' the person crosses the 160-px frame in about a second, so a 4 s window from the subsequence start
  sees them for less than the tracker's 30% coverage floor. Those clips are left out of every arm (raw included), so
  comparisons stay paired, but running is under-represented in the KTH results; report it next to them.
  Fix for later: centre the window on the frames where a person is detected.
- No failures; A6000 evaluations still running (oversubscribed).

## 2026-11-24 11:45: the 2D stick figure collapses on unseen camera angles
| mv_cross (train KTH-like cameras, test high/behind) | action | identity (worst) |
|---|---:|---:|
| raw | 70.1 | 91.1 |
| pose (2D stick, real detector) | **38.7** | 13.5 |
| canon3d_gt (view-free 3D stick) | **90.6** | 57.8 |
(chance: action 16.7, identity 6.2)
- A 2D stick trained on side/eye-level views recognises only 38.7% of actions from ceiling corners and from behind
  (75.0 when views match, mv_random). The view-free 3D stick keeps 90.6: 3D canonicalisation is what makes the
  method angle-agnostic. (The 2D stick's low identity here is the same mismatch hurting the attacker, not privacy.)
- KTH perception done: 2,171 usable clips of 2,391 (219 without a person: running/jogging crossing the frame).
  Profiling the KTH set; then stick, recogniser, re-performance, evaluations, 3D-joint attack follow automatically.

## 2026-11-24 12:00: action recognition on real footage: train on real perceived joints
| recogniser on KTH perceived joints (6 actions, chance 16.7) | test | train |
|---|---:|---:|
| trained on synthetic ground-truth joints (mv_random) | 31.8% | 33.4% |
| trained on KTH's own train split, cross-fitted (`--tag kthrec`) | **92.4%** | 89.7% |
- Real perceived motion is easy to classify; the synthetic-GT model does not transfer (perception noise, real
  movement statistics). Both KTH arms run: `resynth_pred` (synthetic recogniser: the transfer result) and
  `resynth_pred_kthrec` (KTH-trained; the realistic deployable arm). Action labels only, no identity used.
- Demo now uses the KTH-trained recogniser (RDEMO_RECOGNISER overrides): the KTH boxing test clip reads boxing in
  all three windows (was boxing/walking/handclapping). That clip's person is in KTH, so this is not a held-out check.
- mv_random canon3d_gt_trueview: action 85.9, identity 36.6 (P 68): drawing the same skeleton from the true camera
  again buys apparent privacy through view nuisance, as on mp.
- KTH profile: raw identity 94.2 (chance 4.5); identity cues ranked person 0.94, scene 0.89, low-res 0.84.

## 2026-11-24 12:05: learned BDQ is not background-agnostic
| bdq_down32 (learned BDQ, x32 pool) | action | identity (worst) | P |
|---|---:|---:|---:|
| mv_random (random rooms) | 58.0 | 12.0 | 94 |
| mv_ownroom (each person in their own room) | 63.4 | **83.7** | **17** |
(chance: identity 6.2)
- When the room correlates with who is in it (KTH, Charades, any home camera), BDQ's coarse output still carries the
  room's colour/brightness layout and the attacker names 83.7% of people. The stick and re-performance outputs draw no
  pixel of the room and score the same in random and own rooms (canon3d_gt 58.9 vs 59.9). BDQ's earlier good mp/mv
  privacy depended on rooms being random.
- KTH re-performance: both arms generating (~300/2,171 each, two Kimodo jobs on the A100, ~50 min).
- mv queue: 16/23 done; A6000 predicted-action re-performance video evaluation still running.

## 2026-11-24 12:15: check-in
- No new results, no failures. KTH re-performance 700/2,171 per arm (~35 min left). The mv_random predicted-action
  re-performance video evaluation is alive, now in its skeleton attacker (1,000/1,664 keypoint sequences). mv queue
  16/23.

## 2026-11-24 12:25: check-in
- mv_cross bdq_down32: action 49.8 (U 62 of the cross-view raw 70.1), identity 11.3 (P 94). Cross-view hurts BDQ's
  action as it hurts every pixel-domain method; the view-free stick keeps 90.6.
- KTH re-performance 1,100/2,171 per arm (~30 min). mv queue 17/23; mv_random predicted-action re-performance video
  evaluation still in its skeleton attacker. No failures. GOAL.md status table updated.

## 2026-11-24 12:35: check-in
- mv_random pose_canon (2D canonical stick): action 66.0 (U 72), identity 34.4 (P 70).
- KTH: re-performance with the synthetic-trained recogniser done (12:28); KTH evaluations started (raw and the
  view-free stick of perceived motion running, then re-performance and the 2D stick). KTH-trained-recogniser
  re-performance 1,400/2,171. No failures.

## 2026-11-24 12:45: predicted-action re-performance on mv_random, video attackers
| mv_random | action | U | identity (worst video attacker) | P | 3D-joint attacker identity / action |
|---|---:|---:|---:|---:|---:|
| raw | 84.9 | 100 | 99.8 | 0 | 99.0 / 92.0 |
| resynth_gt (oracle action) | 91.7 | 110 | 12.5 | 93 | 10.6 / 92.4 |
| **resynth_pred** (cross-fitted recogniser) | **88.0** | **105** | **14.6** | **91** | **11.8 / 86.3** |
- The deployable version (no true labels anywhere in the release) keeps more action than raw video and leaves every
  attacker within 8.4 points of chance. Demo attack table now shows this row instead of the oracle one.
- A6000 mv queue is empty except mv_cross blur8 (last baseline). KTH: raw and view-free stick evaluations running;
  KTH-trained re-performance 1,700/2,171. No failures.

## 2026-11-24 12:55: check-in; Charades download started
- No new results, no failures. KTH: raw and view-free stick evaluations running on the A100 (~25 min in);
  KTH-trained re-performance 1,900/2,171. A6000: last mv baselines (blur8) running, GPU 1 idle.
- Started the Charades download on the A6000 host (annotations + 480p videos, public AI2 bucket; licence:
  non-commercial research). Charades is the hard real case: in-home, the person films in their own home (room =
  identity, as in mv_ownroom), 157 multilabel actions, most with objects (open a door, hold a cup). Re-performance
  with Kimodo cannot reproduce object interactions, so its utility there will show that limit; the view-free stick of
  the real motion and the room-free property are what it tests. Earlier privharness profile of Charades (results/
  harness/charades): identity cues scene 0.90, person 0.89.

## 2026-11-24 13:10: blur fails; Charades perception started
- blur8: mv_random action 53.6 (U 54), identity 90.1 (P 10); mv_cross action 59.0, identity 59.0. Blur keeps the
  person and loses the task, as before. All mv baselines except mv_ownroom blur8 are done.
- KTH: KTH-trained re-performance generated (13:01), evaluating; raw and view-free stick evaluations still running
  (3 evaluations share the A100).
- Charades downloaded (16 GB, 9,848 videos). `rdemo/charades_real.py` + `rdemo/charades_chain.sh`: one 4 s window per
  video (seconds 4-8), perception in 4 shards on the A6000 GPUs (~1.2 videos/s together, ~2 h), then merge
  (actors with >= 6 usable videos, per-actor ~70/30 split), profile, view-free stick arm, evaluations (raw, stick,
  2D stick, BDQ x32). Re-performance on Charades needs prompts for its 157 object actions (Llama decision).

## 2026-11-24 13:15: check-in
- No new results, no failures. KTH: 3 evaluations sharing the A100 (raw and view-free stick 45 min in). Charades
  perception 782/9,848 (~2 h left). mv_ownroom pose_canon done; mv_ownroom blur8 last mv baseline running.

## 2026-11-24 13:25: first real-footage numbers (KTH, interim: video attackers done, skeleton attacker running)
| KTH, 25 real people, perceived motion | action top-1 | identity top-1, retrained ResNet-50 frames / R3D-18 |
|---|---:|---:|
| raw video | 94.4 | 99.3 / 98.9 |
| view-free stick of the perceived real motion (canon3d_lift) | 90.3 | 26.4 / 32.8 |
| **re-performance, KTH-trained recogniser (resynth_pred_kthrec)** | **82.9** | **1.5 / 5.6** |
(chance: identity 4.0 (25 people), action 16.7; Ilic split; 2,171 clips, KTH running clips mostly left out)
- On real people, re-performance brings both video attackers to chance (5.6 vs 4.0) while 82.9% of actions are still
  recognised (88% of raw). The synthetic result holds on real footage.
- The stick of the perceived real motion leaks less on KTH (32.8) than the ground-truth stick on synthetic people
  (58.9): perception noise hides some style. Still far from chance; the 3D-joint attacker will be stronger.
- Pending for these three: skeleton attacker (running), then the 3D-joint attacker on each release; the
  synthetic-recogniser arm (resynth_pred) and the 2D stick (pose) are queued next.
- mv round 1 complete: mv_ownroom blur8 identity 100.0 (P 0), action 69.1: blur keeps the room.
- Charades perception 1,902/9,848.

## 2026-11-24 13:35: check-in
- No new final results, no failures. KTH: three evaluations still in the skeleton attacker (Keypoint R-CNN over
  2,107 clips, three jobs sharing the A100). Started the KTH 3D-joint attack early (tmux `ktrace`): exports the
  re-performed joints of both re-performance arms, then attacks perceived world joints, their canonical form and both
  re-performance arms (`trace_kth_early.log`). Charades perception 3,092/9,848.

## 2026-11-24 13:45: check-in
- No new results, no failures. KTH skeleton attackers 1,000-1,500/2,107; KTH-trained re-performance joints exported
  831/2,171 for the 3D-joint attack. Charades perception 4,055/9,848.

## 2026-11-24 13:55: check-in
- No new results, no failures. KTH evaluations still in the skeleton attacker; re-performed joints exported
  1,671/2,171 (KTH-trained arm) for the 3D-joint attack. Charades perception 4,686/9,848.

## 2026-11-24 14:05: check-in
- No new results, no failures. KTH evaluations past the skeleton attacker on two arms and into the extra protocols
  (cross_utility, hardest), which retrain attackers; logs advancing. 3D-joint attack: second arm's joints exporting
  (319/2,171). Charades perception 5,275/9,848.

## 2026-11-24 14:15: KTH view-free stick of the perceived motion, final
| kth canon3d_lift, identity top-1 (chance 4.0) | frame ResNet-50 | R3D-18 | skeleton (keypoints read off the stick) |
|---|---:|---:|---:|
| within (Ilic split) | 26.4 | **32.8** | 8.4 |
| cross_utility (held-out actions) | 13.4 | 15.8 | 6.1 |
| hardest | 12.1 | 5.5 | 6.0 |
- Action 90.3 (raw 94.4). Worst case 32.8 (R3D-18, within). Identity mostly does not transfer to actions the attacker
  never saw (15.8): it is "how this person does this action". The skeleton attacker reads the stick poorly (8.4).
- KTH queue: raw and the KTH-trained re-performance still running; the synthetic-recogniser re-performance started.
  3D-joint attack exporting joints. Charades perception 5,820/9,848. No failures.

## 2026-11-24 14:25: check-in
- No new results, no failures. KTH raw and both re-performance arms evaluating; 3D-joint attack exporting the second
  arm's joints. Charades perception 6,116/9,848 (slowed to ~0.5 videos/s: longer decode of 480p sources).

## 2026-11-24 14:40: KTH 3D-joint attacker on perceived real motion; Charades crash fixed
### KTH, 3D-joint attacker (25 real people, 3 seeds; chance identity 4.0, action 16.7)
| release | identity top-1 | action top-1 |
|---|---:|---:|
| perceived world joints | 47.2 (46.6-48.4) | 93.4 |
| canonical perceived joints (content of canon3d_lift) | **45.4** (44.3-47.7) | 92.3 |
| re-performance arms | (joints exporting) | |
- On real footage the joint attacker names 45% from canonical perceived motion: lower than on synthetic ground truth
  (86.6) because perception noise blurs style, and higher than the video attackers on the rendered stick (32.8), so
  the 3D-joint attacker is again the binding one. Canonicalisation removes little (47.2 -> 45.4).
- KTH raw final: action 94.4, identity 99.3 (frame ResNet-50). KTH 2D stick (pose) evaluating.
### Charades
- All 4 perception shards had crashed at their first video decoding to fewer than 100 frames at 25 fps: the 4-8 s
  window was empty and DepthPro2 got no frames. The chain then merged and started profiling a partial set (5,790).
  Fixed: short decodes use their last 4 s, under 1 s is skipped, the Perceiver refuses empty clips. Partial merge
  deleted, chain relaunched (resumes; 6,421 of 9,848 perceived).
- (A `pkill -f` on the VM matched its own ssh command and dropped the session; nothing else was affected.)

## 2026-11-24 14:45: real footage: re-performance at chance against the strongest attacker
### KTH, 3D-joint attacker (25 real people, 3 seeds; chance identity 4.0, action 16.7)
| release | identity top-1 | action top-1 |
|---|---:|---:|
| perceived world joints | 47.2 | 93.4 |
| canonical perceived joints (view-free stick of the real motion) | 45.4 | 92.3 |
| **re-performance, KTH-trained recogniser** | **3.2** (2.2-4.3) | **83.1** |
| re-performance, synthetic-trained recogniser | 3.2 (3.0-3.7) | 58.2 |
- The strongest attacker we have names 3.2% of real people from the re-performed motion: chance (4.0). Video attackers
  (interim) 5.6 / 1.5. Action recognition from the release 83.1 (raw video 94.4).
- The recogniser does not affect privacy (both arms 3.2) but decides utility: 83.1 with a recogniser trained on real
  perceived joints vs 58.2 with the synthetic one (it labels 31.8% of real clips right).
- Demo attack table: KTH real-footage block added at the top.
- Charades perception 7,144/9,848, no crashes since the fix. KTH queue: synthetic-recogniser re-performance and the 2D
  stick evaluating, KTH-trained re-performance finishing its protocols.

## 2026-11-24 15:00: KTH re-performance final; demo timing
- KTH resynth_pred_kthrec final (all attackers, all protocols): action 82.9 (U 85), worst identity 5.6 (R3D-18;
  chance 4.0), P 98; 3D-joint attacker 3.2. Demo table: "interim" removed.
- Demo speed, KTH boxing 12 s, Kimodo 30 / 15 / 8 denoising steps: re-performance 2.2 / 1.6 / 1.2 s per 4 s window
  (most of it is not denoising: skinning, foot clean-up). Measured end to end 0.68 / 0.77 / 0.84x real time, but the
  A100 was running two KTH evaluations (2D pose 2.2 s per window vs 0.8 s on a free GPU). Free-GPU budget per window:
  0.8 pose + 0.55 depth + ~1.5 Kimodo + 0.1 drawing = ~3 s, i.e. ~1.4x real time. Demo default now 15 steps
  (RDEMO_STEPS). Next for speed: overlap perception of window k+1 with re-performance of window k.
- Charades perception 7,882/9,848.

## 2026-11-24 15:10: demo overlaps windows
- Demo pipeline: perception of window k+1 runs in a thread while window k is re-performed (queue of one window).
  KTH boxing 14.4 s: 18.0 s, 0.80x real time, with the A100 at 99% from the KTH 2D-stick evaluation (sequential
  15-step run under the same load: 0.77x). The real-time check needs a free GPU (after the KTH queue).
- No failures. KTH: synthetic-recogniser re-performance and 2D stick still evaluating. Charades 8,471/9,848.

## 2026-11-24 15:15: check-in
- No new results, no failures. KTH: synthetic-recogniser re-performance and 2D stick evaluating. Charades perception
  9,060/9,848 (the 14:28 'merged: 5790' lines in pipeline.log are the deleted partial run).

## 2026-11-24 15:25: check-in
- No new results, no failures. Charades perception 9,644/9,848 (merge, profile and evaluations follow). KTH 2D stick
  and synthetic-recogniser re-performance still evaluating.

## 2026-11-24 15:35: Charades perceived and merged
- Charades perception done (15:26): 9,715 videos usable or tried; 128 without a person. Merged: 9,115 items from 134
  actors with >= 6 usable videos (~70/30 split per actor). Profiling now; then the view-free stick arm and the
  evaluations (raw, stick, 2D stick, BDQ x32) on the 4 A6000 GPUs.
- KTH 2D stick and synthetic-recogniser re-performance still evaluating on the A100. No failures.

## 2026-11-24 15:45: KTH synthetic-recogniser re-performance final; Charades evaluations started
- KTH resynth_pred (synthetic-trained recogniser): action 55.1 (U 50), worst identity 5.2 (skeleton attacker; chance
  4.0), P 99. Same privacy as the KTH-trained arm (5.6), half the utility: the recogniser only moves utility.
- Charades profile (linear probes, 9,115 items, 134 actors): identity raw 65.6 (chance 3.8), cues scene 0.88 >
  person 0.79 > low-res 0.71: the home names the person. Actions (157, multilabel) raw probe mAP 12.8 (chance 2.8),
  cues person 0.93, scene 0.43.
- All four Charades evaluations running in parallel on the A6000 GPUs (view-free stick, raw, 2D stick, BDQ x32).
  KTH 2D stick still evaluating on the A100. No failures.

## 2026-11-24 15:55: check-in
- No new results, no failures. Charades: 4 evaluations 12 min in. KTH 2D stick still on the A100 (99%), so the demo
  real-time check waits for it.

## 2026-11-24 16:05: check-in
- No new results, no failures; all logs advancing. KTH 2D stick in its later protocols. Charades: raw and stick
  training action models (epoch 8/12, 162 s per epoch on 9,115 clips); BDQ x32 adversarial training (epoch 1/10,
  15 min per epoch); 2D stick drawing its output.

## 2026-11-24 16:15: KTH complete; demo faster than real time
### KTH, real footage, final (25 people, 2,171 clips; chance identity 4.0, action 16.7)
| release | action | U | identity, worst video/skeleton attacker | P | 3D-joint attacker identity |
|---|---:|---:|---:|---:|---:|
| raw video | 94.4 | 100 | 99.3 | 0 | 47.2 (perceived joints) |
| 2D stick (pose) | 95.7 | 102 | 45.3 | 57 | - |
| view-free stick of perceived motion | 90.3 | 95 | 32.8 | 70 | 45.4 |
| re-performance, synthetic recogniser | 55.1 | 50 | 5.2 | 99 | 3.2 |
| **re-performance, KTH-trained recogniser** | **82.9** | **85** | **5.6** | **98** | **3.2** |
- On real people, every attacker tried is at or near chance on the release (5.6 video, 3.2 joints), with 85% of the
  action signal kept. Stick figures of the real motion keep 30-45% identity.
### Demo
- Free A100: 14.4 s of KTH video in 9.9 s, 1.45x real time (overlapped windows, 15 Kimodo steps; steady state per
  4 s window ~1.8 s perception, ~1.3 s re-performance). The goal's "near real time on one GPU" is met for one person.
- The demo server had not restarted at ~12:00 (old process still held the port); restarted, answering.

## 2026-11-24 16:25: demo on 3-person scenes
- Three mp test scenes (3 people each, synthetic, 12 s) through the demo: all 3 people found in every window;
  recognised actions mostly right (KTH-trained recogniser on synthetic people: 'handwaving, running, boxing' for
  handwaving, handwaving, walking; 'walking, jogging, jogging' for running, jogging, jogging; 'jogging,
  handclapping, jogging' for handclapping, walking, handclapping). 0.92x real time: re-performance ~0.7 s per person
  per window (sequential Kimodo calls). Batch the people of a window in one Kimodo call next.
- Visual check: the comparison panel (stick of the real motion) shows some people lying flat / cut off at the tile
  edge on high synthetic cameras: gravity from the body axis alone (poster floors) fails there, the known limit.
  The release panel stays upright (re-performance keeps only the ground path and re-levels the body). On KTH's real
  floor the comparison panel was upright.
- Charades evaluations still running (4 on the A6000 GPUs). No failures.

## 2026-11-24 16:40: demo batches people in one Kimodo call
- `Obfuscator.reperform_many`: all people of a window re-performed in one Kimodo call (per-sample path constraints).
  3-person scenes 0.92x -> 1.02x real time; 1 person 1.47x (unchanged). Server restarted with it.
- Charades evaluations still running (4 on the A6000 GPUs). No failures.

## 2026-11-24 16:45: check-in
- No new results, no failures. Charades: raw and view-free stick training attackers; BDQ x32 adversarial epoch 4/10
  (its in-loop adversary is at 11.0%, chance 3.8; in-loop adversaries understate leakage, the retrained attackers decide); 2D stick still drawing its output
  (Keypoint R-CNN over 9,115 x 100 frames, GPU 2 busy).

## 2026-11-24 16:55: check-in
- No new results, no failures. Started the Charades 3D-joint attacker (perceived world joints and canonical joints,
  134 actors) on A6000 GPU 0 alongside the evaluations.

## 2026-11-24 17:05: check-in
- Charades 3D-joint attack crashed: Charades actions are multilabel and the TCN head is single-label. Fixed
  (traceattack scores only multiclass targets; for Charades that is identity) and relaunched.
- Charades video evaluations still running. No other failures.

## 2026-11-24 17:15: Charades 3D-joint attacker
| Charades, 134 actors, 3D-joint attacker (3 seeds) | identity top-1 |
|---|---:|
| perceived world joints | 20.5 (20.0-21.4) |
| canonical perceived joints (content of the view-free stick) | 14.1 (13.7-14.7) |
(chance 0.7 = 1/134; 4 s windows of everyday home activity, mostly slow movements)
- In real homes the person's motion alone still names them at ~20x chance (14.1%), lower in absolute terms than KTH
  (45.4 of 25 people) because the movements are slower and the actor pool is 5x larger. Canonicalisation removes
  about a third (20.5 -> 14.1): more than on KTH, likely because Charades camera placement varies per home and is
  itself identifying.
- Charades video evaluations (raw, view-free stick, 2D stick, BDQ) still running (~1.5 h in). No failures.

## 2026-11-24 17:25: check-in
- No new results, no failures. Charades video evaluations ~1h45 in.

## 2026-11-24 17:35: check-in
- No new results, no failures. Charades video evaluations ~1h55 in.

## 2026-11-24 17:45: Charades interim (video attackers done, skeleton attacker running)
| Charades, 134 actors, 157 multilabel actions | action mAP | identity top-1 (ResNet-50 frames / R3D-18) | 3D-joint attacker |
|---|---:|---:|---:|
| raw video | 10.8 | 86.0 / 90.0 | 20.5 (perceived joints) |
| view-free stick of perceived motion | 5.2 | 9.0 / 10.7 | 14.1 |
| 2D stick | 6.1 | (running) | - |
(chance: identity 0.7; action mAP chance ~2.8 = mean class prevalence)
- In real homes the stick removes almost all of the room: identity 90.0 -> 10.7 (still ~15x chance, and the joint
  attacker reads 14.1 from the same motion).
- But it keeps only ~30% of Charades' action signal above chance ((5.2-2.8)/(10.8-2.8)): Charades actions are about
  objects (cup, door, phone) that a skeleton does not show. This is the honest limit of skeleton releases for
  object-centric activity; re-performance cannot fix it either (and needs prompts for these actions anyway).

## 2026-11-24 17:55: check-in
- No new results, no failures. Wrote rdemo/SUMMARY.md: method, results across synthetic / KTH / Charades (interim),
  what the demo can and cannot claim, open items.

## 2026-11-24 18:05: check-in
- No new results, no failures. Charades evaluations ~2h25 in.

## 2026-11-24 18:15: check-in
- No new results, no failures; Charades logs advancing.

## 2026-11-24 18:25: check-in
- No final results, no failures. Charades evaluations ~2h45 in.
- Charades 2D stick interim: action mAP 6.1, identity 22.4 (frame ResNet-50; R3D-18 running), twice the view-free
  stick's 10.7 at similar action: the 2D stick keeps the person's on-screen size and position in their own room.

## 2026-11-24 18:35: check-in
- No new results, no failures. Charades evaluations ~2h55 in.

## 2026-11-24 18:45: Charades view-free stick final; 2D stick interim
- charades canon3d_lift final: action mAP 5.2, worst identity 10.7 (R3D-18, within; chance 0.7).
- charades pose (2D stick) interim: action 6.1, identity 25.7 (R3D-18) / 22.4 (frames): the 2D stick leaks 2.4x more
  than the view-free stick at similar action. Raw and BDQ still running. No failures.
- Protocols for the Charades view-free stick: within 10.7 (R3D) / 9.0 (frames) / 3.8 (skeleton); cross_scene (attacker
  tested on room types it never trained on) 9.5 / 9.1 / 2.1. Identity barely drops across room types: what the stick
  leaks is the person's movement, not the room.

## 2026-11-24 18:55: Charades raw final
- charades raw final: action mAP 10.8, identity 90.0 (R3D-18). View-free stick: U 34, P 89.
- BDQ x32 interim: action mAP 4.3 (U ~19, below the stick's 34); its identity attackers still running. 2D stick
  final protocols running. No failures.

## 2026-11-24 19:05: check-in
- No new results, no failures. Charades BDQ attackers and 2D stick protocols running.

## 2026-11-24 19:15: BDQ leaks real homes (Charades, interim)
- Charades bdq_down32 interim: action mAP 4.3 (U ~19), identity 42.0 (frame ResNet-50; R3D-18 running), against the
  view-free stick's 10.7 at action 5.2. The own-room synthetic result (BDQ 83.7 vs stick 59.9) holds on real homes:
  a coarse pixel release still carries the room, and in home video the room is the person.

## 2026-11-24 19:25: check-in
- No new results, no failures. Charades BDQ video attacker and 2D stick protocols running.

## 2026-11-24 19:35: Charades BDQ video attacker
- charades bdq_down32 within: R3D-18 58.7, frame ResNet-50 42.0 (chance 0.7), action mAP 4.3. 5.5x the view-free
  stick's 10.7, with less action. Remaining: both arms' extra protocols (cross_scene), then final.

## 2026-11-24 19:45: check-in
- No new results, no failures. Last two Charades evaluations (BDQ, 2D stick) in their cross_scene protocol.

## 2026-11-24 19:55: check-in
- No new results, no failures. Charades BDQ and 2D stick finishing cross_scene.

## 2026-11-24 20:05: check-in
- No new results, no failures.

## 2026-11-24 20:15: check-in
- No new results, no failures.

## 2026-11-24 20:25: check-in
- No new results, no failures. Last two Charades evaluations on their second cross_scene attacker.

## 2026-11-24 20:35: Charades complete; every planned evaluation done
| Charades (134 actors, 157 object actions) | action mAP | U | worst identity | P |
|---|---:|---:|---:|---:|
| raw video | 10.8 | 100 | 90.0 | 0 |
| 2D stick | 6.1 | 44 | 25.7 | 72 |
| view-free stick of perceived motion | 5.2 | 34 | 10.7 | 89 |
| learned BDQ x32 | 4.3 | 23 | 58.7 | 35 |
(chance identity 0.7; action mAP chance ~2.8)
- In real homes the view-free stick is the most private release measured (P 89) and BDQ the least (P 35, lower
  utility too). Skeleton releases lose most of Charades' object-centric action signal (U 34-44).
- Nothing is running now except the demo server (A100, tmux `demo`). Both hosts' GPUs are free.

## 2026-11-24 22:00: open-vocabulary actions with TMR (user approved the Llama-3 mirror)
- Kimodo's text-encoder tree installed on the A100 from the ungated Llama-3-8B-Instruct mirror (vm_setup.sh checks
  every shard's SHA-256 against meta-llama's; Llama 3 Community License). 203-prompt bank (`rdemo/openvocab.py`):
  KTH 6 + kimodo_lab's 40 open prompts + Charades' 157 classes, embedded for Kimodo generation and for TMR.
- TMR reads SOMA-30 joint positions at 30 fps; `to_soma30` maps our H36M-17 (copy, interpolate along bones, extend
  hands/toes) and resamples 25 -> 30 fps.
| TMR input (KTH actions) | top-1 among KTH's 6 (chance 16.7) | top-1 / top-5 among 203 prompts |
|---|---:|---:|
| synthetic ground-truth joints (via H36M-17 -> SOMA-30) | **80.2%** | 49.5% / 79.7% |
| synthetic, perceived (same pipeline as real) | 30.1% | 0.0% / 2.9% |
| real KTH, perceived | 27.5% | 2.5% / 12.0% |
- The mapping is not the problem (80% zero-shot on clean motion, mostly jogging<->running confusion). Perceived 3D
  motion is: 13 cm PA-MPJPE and gravity error move it off TMR's mocap distribution. Tried and ruled out: temporal
  smoothing (sigma 2/4: no change), root-path smoothing (no change), body tilt (median 6.8 deg), wrist positions
  (match GT); wrist speeds are inflated on perceived motion (jitter in depth), smoothing did not recover TMR.
- A recogniser TRAINED on perceived joints reads them fine (92.4% on KTH), so the information is there; zero-shot TMR
  just cannot see it through perception noise.
- Demo: `RDEMO_OPEN=1` switches to TMR prompts (experimental; KTH boxing -> 'A person is holding a blanket.' in every
  window); default stays the closed 6-action recogniser. Speed unchanged (1.45x real time).
- Fix options: (a) a motion refiner trained on synthetic pairs (perceived -> ground truth joints; no action labels,
  so open vocabulary is kept), applied before TMR; (b) a stronger 3D pose model (e.g. rtmlib RTMPose3d, or a body-mesh
  model) to shrink the perception gap.

## 2026-11-24 22:10: motion refiner (user chose it over a stronger 3D pose model)
- Training pairs: `rdemo/perceive_set.py` runs the real perception pipeline over every clip of mv_random, mv_cross
  and mv_ownroom (~5,200 clips, train and test, any camera angle and room), 4 shards on the A6000 host (~1 h).
- Diagnosis on the first 161 test pairs: body-relative error 37 cm, root-path error 160 cm. In-place actions show
  1.95 m of perceived travel (GT 0.26: depth jitter accumulates); walking 2.8 m (GT 6.9): the synthetic camera pans
  with the walker, and perception assumes a static camera. Real handheld video pans too.
- So `rdemo/refiner.py` works on body-relative pose + root velocity: it corrects the pose and predicts the root
  velocity from the whole body's motion (gait), then integrates it: robust to camera motion and jitter. Residual
  dilated temporal conv net, loss on pose, pose velocity and root velocity; trained only on synthetic pairs, no action
  or identity labels (open vocabulary kept).
- Smoke run (413 pairs, 20 epochs): body error 34.5 -> 12.6 cm, root path 164 -> 130 cm. TMR with it: top-5 among
  203 prompts 2.9 -> 17.6% (synthetic perceived), 12.0 -> 24.2% (KTH); 6-way unchanged (27-32%).
- Full run chained: perception done -> 60-epoch training on all three sets (tmux `refiner`, A6000) -> copied to the
  A100 -> TMR benchmark (laptop relay).

## 2026-11-24 22:35: full motion refiner: real gain, not yet enough for open vocabulary on real footage
- Perception over all 5,184 mv clips finished faster than estimated (22:20); refiner trained 60 epochs on the three
  sets' train splits (2 min). Held-out synthetic test: body error 33.3 -> 9.4 cm, root path 173.5 -> 79.3 cm.
| TMR input | among KTH's 6 | top-1 of 203 | top-5 of 203 |
|---|---:|---:|---:|
| synthetic perceived, before -> after refiner | 30.1 -> **37.2** | 0.0 -> 13.0 | 2.9 -> **27.6** |
| real KTH perceived, before -> after | 27.5 -> **31.5** | 2.5 -> 6.5 | 12.0 -> **33.8** |
| clean ground truth (check), before -> after | 80.2 -> 69.8 | 49.5 -> 40.7 | 79.7 -> 76.5 |
- Clear gains in ranking (top-5 x3 to x10), small in the 6-way pick; the refiner costs some accuracy on clean input it
  never saw. On KTH the remaining errors are boxing -> handwaving and walking -> running: the synthetic-to-real gap
  again (the refiner only saw synthetic perception errors).
- Demo: RDEMO_OPEN=1 now refines before TMR (recognition only; the released path is unchanged, so privacy numbers
  hold). KTH boxing 24 s: 'opening a laptop', 'waves both arms above their head' x2, 'opening a book' (was 'holding a
  blanket' x4). Still experimental; the closed 6-action recogniser (92.4%) stays the default.
- Next lever for real footage: real training data with 3D ground truth from varied cameras (refiner) and with
  identities (privacy evaluation). User asked for open datasets with varied camera placement, people count and video
  type.

## 2026-11-25 01:45: real-footage datasets for robustness (user approved downloading all three + UCF-Crime)
On the A6000 host under ~/work/data/raw/ (data stays on the VM; nothing redistributed):
| dataset | why | access / licence | state |
|---|---|---|---|
| AIST++ (30 dancers, 9 views, 3D keypoints, SMPL) | refiner on real perception errors; privacy across views with real identities | annotations CC BY 4.0 (downloaded, 5.5 GB); videos: AIST Dance DB terms (free for research; commercial use needs a licence; no redistribution) and an application form the USER must submit first | annotations done; videos wait for the form |
| CMU Panoptic, 6 haggling sequences (3 people each, 8 HD views) | multi-person refiner training, many viewpoints | non-commercial research; cite Panoptic papers | 1/6 done (~12 GB per sequence) |
| Harmony4D, Voxel51 HF mirror (39 sequences, 2 people in close contact, 20+ views, 3D keypoints + SMPL + subject) | multi-person, outdoor, contact; 24 subjects for privacy | licence not specified by the authors | done (51 GB) |
| UCF-Crime, authors' Dropbox (anomaly parts 1-4, normal event/testing videos, annotations; training-normal 67 GB skipped) | CCTV stress test for perception (overhead, low-res, night, crowds) and anomaly-type utility; NO identity labels, so no privacy measurement | research dataset from the CVPR 2018 authors (cite Sultani et al.); scraped real incidents: keep on the VM, aggregate numbers only, no frames in pages or the demo | downloading (~29 GB) |
- The Kaggle copy the user found is a UCF-Crime re-upload with licence 'Unknown'; the authors' release was used instead.

## 2026-11-25 02:00: real-footage runs launched (user: "go ahead")
- Harmony4D (Voxel51 mirror): 39 sequences, 2 people in close contact, 20 exo GoPros 4K, 3D COCO-17 per subject at
  20 fps. Subjects are 'aria01'/'aria02' within each sequence (not linked across sequences): training data for the
  refiner, NOT an identity benchmark. Panoptic has the same limit; AIST++ (30 dancers) is the only real-identity
  multi-view set here and waits on the user's AIST form.
- `rdemo/real3d.py`: streams the 5.5 GB frames.json (ijson, C backend) for cam01's 3D poses -> gt/<seq>.npz; then per
  sequence 7 of 20 cameras, whole video at 25 fps / short side 240, 4 s windows -> real perception -> pairs with the
  ground truth (COCO -> H36M, levelled by a floor plane fitted to the ankles, matched by projected pelvis). Sequences
  split ~25% test by hash. tmux `h4dx` (extract) then `h4d` (4 GPU shards -> refiner retrained on synthetic + real
  pairs x3, reports body / root-path error on REAL held-out sequences).
- `rdemo/ucf_stress.py`: UCF-Crime CCTV stress test, 300 videos x 3 windows over 4 GPUs (tmux `ucfst`, after unzip):
  people tracked, seen ratio, inferred camera tilt, floor/body agreement, time. Aggregates only, no frames kept.
- Laptop relay: copies refiner_real.pt to the A100 and reruns the TMR benchmark (KTH, synthetic perceived, clean).
- Panoptic still downloading (2/6 sequences); its pairs will need a COCO-19 adapter (next).

## 2026-11-25 03:00: UCF-Crime CCTV stress test; first real-pair refiner; Harmony4D matching bug
### UCF-Crime (299 videos, 886 four-second windows, 1.6 s each; aggregates only)
- People tracked per window: none 47%, 1: 23%, 2-3: 18%, 4+: 12%. Tracked people seen in a median 73% of the window.
- Inferred camera tilt (windows with people): median 22 deg; 32% above 30 deg, 13% above 45 deg: real overhead
  CCTV, unlike KTH. Floor plane and body axis agree within 40 deg in only 58% of windows (gravity uncertain in 42%).
- No-person rate is highest for Arson 81%, Explosion 73%, RoadAccidents 69%, Stealing 68% (many windows show cars or
  fire, not people) and lowest for Assault 23%, Robbery 27%, Shoplifting 28%. Without person counts we cannot split
  empty windows from misses; next: a stronger reference detector on keyframes for a recall estimate.
### Refiner on real pairs, first try
- Only 109 Harmony4D pairs (64 train / 45 test) came out, from 10 of 39 sequences. Even so, on REAL held-out
  sequences: body error 25.5 -> 17.5 cm, root path 154 -> 89 cm; TMR on real KTH among the 6: 31.5 -> 35.5%
  (top-5 of 203: 33.8 -> 30.5%); synthetic perceived 37.2 -> 36.0%.
- Cause of the low count: Harmony4D's 3D poses are not in the COLMAP frame of its camera parameters (projected pelvis
  lands at the image corner), so matching perceived tracks to subjects failed outside a few sequences. MMA scenes also
  have referees and spectators (15 tracks in one window). Fixed: re-extract each exo camera's own annotated 2D pelvis
  and match against it (threshold 8% of image width). (A first guess, annotation gaps, was wrong: 0 of 39 sequences
  have gaps.) Chain relaunched (tmux `h4d3`), relay will rerun TMR.
- Panoptic: all 6 sequences downloaded (~70 GB); adapter next.

## 2026-11-25 03:55: real pairs
- Harmony4D pairs v3 (matched by each camera's annotated 2D pelvis): 1,439 pairs from 274 camera views (was 109
  with 3D projection), 1,111 train / 328 test. Refiner retraining on synthetic + Harmony4D (refiner_real2.log).
- Panoptic: 256 pairs from 15/48 views so far. Uneven per view (30-37 on most, 3 on some cameras that see little of
  the group); people change every ~70 s (successive 3-person haggling games, new body ids), so windows across a change
  are dropped. 170224_haggling_a1 has an empty pose archive (10 KB, no 3D bodies released): 0 pairs, 5 of 6 sessions
  contribute.

## 2026-11-25 04:00: refiner trained on 1,439 real Harmony4D pairs
- Real held-out Harmony4D sequences (328 pairs): body error 27.6 -> 17.3 cm, root path 221.5 -> 145.0 cm.
| TMR | none | synthetic refiner | real v1 (109 pairs) | real v2 (1,439) |
|---|---:|---:|---:|---:|
| real KTH, among 6 | 27.5 | 31.5 | 35.5 | **35.7** |
| real KTH, top-5 of 203 | 12.0 | 33.8 | 30.5 | 31.2 |
| synthetic perceived, among 6 | 30.1 | 37.2 | 36.0 | 35.1 |
| clean GT, among 6 | 80.2 | 69.8 | 63.5 | 69.5 |
- 13x more real pairs improve the motion itself but not KTH recognition: the plateau is not data quantity. On KTH,
  boxing / clapping / jogging / walking mostly collapse to 'handwaving'; KTH (160x120 greyscale) looks unlike
  Harmony4D / Panoptic. Fairer next test: open-vocab recognition on held-out Harmony4D clips, which carry activity
  labels (mma, grappling, ballroom, sword, hugging), after adding matching prompts to the bank.
- Demo: RDEMO_OPEN now refines with refiner_real.pt (synthetic + Harmony4D; beats the synthetic refiner on real
  KTH, 35.7 vs 31.5). Combined refiner with Panoptic still pending.

## 2026-11-25 04:20: open-vocab on real Harmony4D activities: TMR does not cover interactions
- `rdemo.openvocab bench-pairs`: 5 activity prompts (mma, grappling, ballroom, sword, hugging), TMR picks one for each
  of the 328 held-out Harmony4D pairs (test split; sword 204, grappling 73, hugging 37, mma 14; chance 20%).
- Ground-truth motion 22.9%, perceived 13.4%, refined (refiner_real) 15.9%. Even clean motion is at chance: these are
  two-person interactions seen through one person's 4 s window, unlike the single-person everyday motions TMR knows.
  So this test cannot rank refiners; it shows open-vocab recognition via TMR does not extend to interaction
  activities, independent of perception quality. (For those, a recogniser trained on perceived motion with the
  activity labels is the working route, as on KTH: 92.4%.)
- Panoptic pairs ~1.5 h more; combined refiner then benchmarked automatically.

## 2026-11-25 04:45: two bugs in the Panoptic / combined-refiner chain
- The 'combined' refiner was trained without Panoptic: in `--real ~/a,~/b` the shell expands only the first `~`, so
  it found 0 Panoptic pairs and reproduced refiner_real (identical KTH numbers, 35.7%). Retraining with $HOME paths.
- Two of four Panoptic shards were killed by the kernel OOM killer (89-107 GB RSS): rdemo.demo.pipeline.read_video
  kept every decoded frame at full resolution and resized at the end (a 10 min 1080p view is ~90 GB). Now resized
  as frames arrive (also protects the demo from long uploads). Only 27/48 views (726 pairs) had finished; relaunched
  (finished views are skipped), then the combined refiner retrains and the relay reruns the TMR benchmark.

## 2026-11-25 06:20: NVIDIA GEM-X and BONES-SEED (user: try GEM-X; accepted BONES-SEED's gate)
- NVIDIA releases checked (user's list): GEM-X (SOMA video -> motion, moving cameras, public weights, NVIDIA Open
  Model License: commercial use allowed) is the one aimed at our weakest link; MotionBricks (real-time SOMA motion,
  public weights) for real-time re-performance later; BONES-SEED (288 h SOMA mocap, text labels; gated) for an
  open-vocab recogniser. ARDY: no public release found. SOMA Retargeter / ProtoMotions / GEAR SONIC: robot (G1)
  tooling, not this pipeline.
- GEM-X installed on the A100 (~/gemx, own venv: PyTorch 2.10, py-soma-x 0.3.3; weights 7.4 GB). Output: SOMA
  parameters in camera and world coordinates (world y up; KTH boxer feet->head 1.48 m, ~3 deg off vertical); joints
  via its SOMA adapter (77 joints; the name list has a leading 'Root' not in the joints). Follows only the primary
  person; KTH needs --camera static (not enough background for its homography camera estimate).
- `rdemo/gemx_runner.py`: models loaded once (the release CLI reloads them per call). Per 12 s KTH clip: 103 s with
  the release config's CPU YOLOX-X detector (68 s of it), 43 s with the detector on GPU (onnxruntime-gpu 1.22 in its
  venv): 0.28x real time vs our pipeline's 1.45x. Remaining time: ViTPose-huge keypoints 17 s, pose features 13 s.
- Running on the A100: GEM-X on the same 400 KTH test clips (static camera) and the same 240 synthetic mv_random test
  clips as our perception benchmark (background camera); `rdemo.openvocab bench --joints gemx:<dir>` feeds its
  SOMA-77 joints to TMR natively.
- BONES-SEED (soma_uniform 45 GB + metadata + NVIDIA SEED timeline annotations) downloading on the A100 with the
  user's HF login (the user ran the login on the A100 themselves).

## 2026-11-25 06:40: comparison videos (re-performance vs original), refiner_all v2, a KTH arm bug, HF login host
- `rdemo/compare_videos.py` -> results/rdemo/compare/ (MP4 + GIF; synthetic and KTH only). Per clip: side by side
  (original, zoomed crop following the person | real motion's view-free stick figure | released re-performance with
  its action text) and a ghost overlay (real skeleton cyan, re-performance orange at 60% on the footage).
  `uncanon` inverts skel.canonicalize per person (yaw, start, floor shift, stride scale; checked: real pelvis path
  recovered to <1 mm), then the original camera: the renderer's true camera (reprojects joints2d to <0.001 px), or
  for KTH perception re-run on the clip (identical to the stored joints, 0.0 m; cam = world @ cam_to_world(up)).
  The ghost is skinned from the stored motions/ (in the real canonical frame); the arm's joints/ were
  re-canonicalised on Kimodo's own facing, so they cannot be aligned to the footage.
- Faithfulness (path = mean pelvis ground distance, world; pose = per-frame PA-MPJPE; refs = the real motion vs
  another person's real take of the same action / of a different action):
  | clip | camera | recognised | path m | pose cm | same-action ref | other-action ref |
  | syn walking p13_walking_t4_v0 | 57 up, 152 from front | walking | 0.030 | 7.7 | 9.3 | 14.9 |
  | syn boxing p09_boxing_t5_v1 | 56 up, 118 | boxing | 0.026 | 7.3 | 12.8 | 15.0 |
  | syn handwaving p00_handwaving_t4_v0 | 56 up, 151 | handwaving | 0.021 | 8.4 | 6.9 | 16.3 |
  | syn running p00_running_t5_v1 | 55 up, 49 | running | 0.025 | 14.3 | 9.9 | 16.4 |
  | kth boxing person01_boxing_d3_s1 | tilt 14 | boxing | 0.030 | 11.8 | 9.4 | 12.9 |
  | kth walking person01_walking_d4_s1 | tilt 3 | walking | 0.035 | 14.4 | 10.4 | 14.5 |
  Path followed within 2-4 cm. Pose: the re-performance is about as far from the real motion as another person
  doing the same action, and closer than a different action, except running and KTH walking (at the other-action
  level). Per-frame PA-MPJPE mixes phase with pose (no time warping), and the same/other-action gap is only 4-9 cm,
  so it is a coarse scale. All six clips were recognised correctly: these show agreement cases only.
- KTH ghosts: the perceived (cyan) skeleton reprojects onto the 2D pelvis exactly, but on person01_walking_d4 it is
  ~25% smaller than the person: DepthPro2 put him ~25% too far away (f estimated 437 px there vs 1246 px on the
  boxing clip). Said in the video.
- BUG (KTH arm, and any set where one `source` holds several clips): resynth keys motions by
  `{source}_m{k}` so the views of one synthetic take share a motion. On KTH the source is the video, so its 4 segments
  share ONE motion (558 motions for 2171 clips), generated from the first segment's path and predicted action.
  Segments 2-4 of every video were re-performed along segment 1's path. Action accuracy on resynth_pred_kthrec
  (82.9%) used segment 1's prediction for all four; identity numbers are, if anything, optimistic for privacy
  (the path carried less of the clip's own trace). Charades (source = video) likely has the same issue. The comparison
  clips are first segments (asserted), whose stored motion is their own. Fix: key by item id where sources are not
  multi-view takes, then re-run those arms.
- refiner_all v2 (synthetic + Harmony4D + Panoptic, all 48 views): KTH TMR among-6 28.5% (top-5 of 203: 23.3%)
  vs refiner_real 35.7%: Panoptic's studio pairs hurt transfer to KTH. The demo keeps refiner_real.
- Correction to 06:20: the user's HF login landed on the A6000 (whoami ok, token present), not the A100 (not logged
  in): the BONES-SEED download failed there with "requires approval". It can run on the A6000.

## 2026-11-25 06:40: check-in (refiner runs, GEM-X)
- Refiner chain on the A6000 is complete, no tmux left: Harmony4D 1,439 pairs, Panoptic 1,360 pairs (48 views),
  refiner_real v2 and refiner_all v2 trained; both TMR relays done. Best on real KTH among 6: refiner_real v2 35.7%
  (top-5 31.2%) vs 27.5 / 31.5 / 35.5% (none / synthetic / real v1) and refiner_all v2 28.5%. Best top-5 of 203 is still
  the synthetic refiner (33.8%). The A100's refiner_real.pt is v2 (md5 match), which RDEMO_OPEN loads by default, so
  the demo already uses the best one; nothing switched. (The running demo is in the default closed-set mode.)
- GEM-X synthetic run: 17 of the first 39 mv_random clips failed with --camera background ("not enough visible
  background to estimate camera motion"). gemx_runner now retries such clips with a static camera and records
  `camera` per clip; error files removed and the run restarted (the first two retried clips now succeed). KTH run
  (static camera): 60/400 at ~25 s/clip, no failures.

## 2026-11-25 09:15: GEM-X benchmark (perception swap test)
- Runs finished: 400 KTH test clips (static camera, 0 failed, 10,431 s) and 240 mvr_mini synthetic clips (background
  camera with the static fallback, 0 failed, 4,535 s). The fallback was needed on 119 of 240 synthetic clips (two
  error messages: "not enough visible background", "Background camera tracking was lost"; the second was first
  missed by a case-sensitive check, fixed). GEM-X speed: ~29 s per 4 s clip on the A100 (0.14x real time; ours
  ~1.3 s, about 20x faster).
- Synthetic accuracy vs ground truth (`rdemo.gemx_runner eval`, median cm; our perceived_fused on the same clips):
  | camera mode | n | GEM-X canon / path / world / PA | ours canon / path / world / PA |
  | background | 121 | 5.7 / 14.6 / 6.5 / 4.1 | 18.1 / 41.1 / 18.3 / 11.6 |
  | static fallback | 119 | 6.7 / 15.8 / 7.0 / 4.0 | 21.8 / 174.2 / 21.6 / 13.2 |
  | all | 240 | 6.1 / 14.7 / 6.7 / 4.1 | 20.3 / 84.5 / 20.0 / 12.8 |
  ~3x better body, ~6x better root path. Caveat: the synthetic people are SOMA bodies, so GEM-X's joints share the
  ground truth's joint definitions while our lifter's H36M convention adds a constant offset; the real-footage TMR
  numbers below are the fairer test.
- TMR (open vocabulary, 203 prompts) on GEM-X's H36M joints through our canonical path:
  | input | KTH among 6 | KTH top-5 of 203 | mvr_mini among 6 | mvr_mini top-5 |
  | ours, no refiner | 27.5 | 12.0 | | |
  | ours + synthetic refiner | 31.5 | 33.8 | 37.2 | 27.6 |
  | ours + refiner_real v2 | 35.7 | 31.2 | 35.1 | 25.1 |
  | **GEM-X, no refiner** | **50.2** | 36.0 | **58.8** | 46.7 |
  | GEM-X + refiner_real v2 | 43.8 | **40.7** | 51.7 | **48.3** |
  GEM-X is the best perception we have tried for recognition: +14.5 points among 6 on real KTH and +23.7 on
  synthetic, and it beats every earlier top-5 too. Our refiner (trained on our perception's errors) hurts GEM-X's
  top-1 and helps its top-5. Remaining confusions are TMR's, not perception's: boxing and handclapping -> handwaving,
  jogging -> running (also seen on clean ground truth, 80.2% among 6).
- Bug fixed: the `gemx:` route in openvocab.bench fed GEM-X's raw world SOMA-77 to TMR natively, which collapsed to
  "walking" (18.0% among 6 on KTH, 17.9% on mvr_mini) and silently ignored --refiner. It now uses GEM-X's H36M
  joints through the canonical path (verified: 50.2%).
- Demo: not switched. GEM-X is 0.14x real time (needs ~7x the A100 to be real time) and follows only the primary
  person. The closed-set KTH recogniser on our perception (92.4% on KTH) stays the demo default; for open
  vocabulary, GEM-X would make sense as an offline "accurate" mode, or as the perception that produces training data
  for a faster recogniser.

## 2026-11-25 16:50: demo server deadlock fixed
- Every upload hung in 'processing' with the GPU idle; each job left a forked, single-threaded copy of the server
  waiting on a futex. Cause: write_video used imageio-ffmpeg, which starts ffmpeg with preexec_fn=os.setpgrp (Python
  code between fork and exec); in the server's 200+-thread process that fork deadlocks. The same pipeline from the
  CLI was fine (12 s of KTH in 7.2 s). write_video now pipes raw frames into ffmpeg via Popen without preexec_fn.
- After the fix, two held-out KTH clips (person01 walking d4, boxing d3; 12 s each) through the live server:
  1.62x and 1.99x real time, actions walking / boxing in every window with a person.

## 2026-11-25 17:40: demo runs on the laptop; VMs ready to terminate
- Everything the demo needs was copied to ~/rdemo_local (5.5 GB, outside the repo; layout in rdemo/demo/LOCAL.md):
  Kimodo + SOMA-X sources, HF cache (Kimodo, TMR, SOMA-X), DepthPro2, rtmlib ONNX, VideoPose3D, Kimodo text cache and
  personas, recogniser and refiners; plus vm_backup/ (697 MB: every result JSON and log, GEM-X joints, real 3D pairs,
  KTH perceived joints, all generated Kimodo motions; no video frames; UCF-Crime only as aggregate JSON).
- Code made portable: device = CUDA, else Apple MPS, else CPU (RDEMO_DEVICE); Kimodo on CPU on Macs (it uses float64,
  which MPS lacks); RDEMO_GEN / RDEMO_VP3D / RDEMO_JOBS paths; rdemo/demo/run_local.sh (offline, sets TORCH_HOME and
  HF_HUB_CACHE) and setup_local.sh. Kimodo's MotionCorrection C++ module uses x86 SSE/AVX and does not build on ARM:
  installed with SKIP_MOTION_CORRECTION_IN_SETUP=1 (no foot-skate cleanup locally).
- Server bug fixed: an upload during startup model loading built a second Obfuscator in parallel and Warp failed
  ("entering a tape while one is already active"); model construction is now locked.
- Laptop (M5 Pro): 12 s KTH clips in 60 s (CLI) and 46 s (web server), 0.20-0.26x real time, same actions as the A100.
- Open-vocabulary mode on the laptop: TMR wanted the 16 GB Llama-3 encoder at load; it now loads with Kimodo's
  cached prompt embeddings (wrapped as an nn.Module) when TEXT_ENCODERS_DIR is absent, and runs on the CPU on Macs
  (float64). End to end: 12 s in 55 s, Kimodo performs TMR's prompts from the cache.
- Half-hourly VM check-in stopped: the VMs are ready to terminate.

## 2026-11-26: showcase (every method side by side) and what it shows on stock footage
- `rdemo/showcase/` (README there): upload or pick a clip, see six versions frame-synced, each with its measured KTH
  scores: original 99.2 / 97.5 (identity / action), motion map 64.2 / 93.1, 2D stick 55.7 / 97.7, standard stick
  pixelated (harness pick) 13.9 / 88.6, view-free 3D stick 45.4 / 90.3, Kimodo re-performance 5.6 / 82.9
  (provisional). BDQ omitted: its trained weights were never copied off the VMs. Minimal Apple-style page (light and
  dark), standard-library server, 127.0.0.1 only, uploads stay local. Runs on the laptop.
- 13 prepared clips: 9 Pixabay (API; key kept outside the repo; author + page link shown, responses cached 24 h per
  the API terms), 2 KTH (person01, held out), 2 synthetic Kimodo scenes. 10 s each (one Pixabay source is 5 s).
- Recognised vs what a person sees (closed six-action KTH recogniser, majority over windows):
  KTH boxing ok, KTH walking ok; synthetic pair 1/2; synthetic runner from above -> boxing; Pixabay jogger ok, road
  runners jogging/running (close), hiker walking in 1 of 3 windows, boxer -> jogging, walker toward camera ->
  jogging, street pair -> jogging; dancing / tai chi / skateboarding are outside the six. The recogniser that is 92%
  on KTH does not transfer to stock footage. Checked it is not the hip path: smoothing or freezing the root changes
  nothing (the TCN reads body pose). TMR restricted to the six did better on the same windows (boxing for the boxer;
  walking with the refiner), so the next step is a recogniser trained on varied, perceived motion (GEM-X quality).
- Perception on stock footage: body-axis gravity tilts a person walking toward the camera 41 deg (level camera gives
  2 deg); not changed (the body axis fixed the high synthetic cameras), recorded here.
- Fixes: a NaN frame in perceived joints is now filled over time (it made Kimodo return NaN rotations: "SVD did not
  converge"); Kimodo retries without the path constraint if its output is not finite; RDEMO_MAX_PEOPLE (showcase
  default 4, by time seen x size) keeps crowd clips readable (17 people became 17 slivers); the pipeline keeps 2D
  keypoints and canonical joints per window and reports progress.
- Laptop speed: 10 s single-person clips in 24-37 s; crowds (4 people kept, all tracked) 2-3 min.

## 2026-11-26 (later): BDQ panel, smoothed 2D stick, harness on Apple MPS; laptop re-test stopped
- Showcase now has 8 panels: + "BDQ, visible" (fixed BDQ: luminance, blur 1 px at 120 px, difference over 2 frames
  x10, 9 levels; the original fixed/learned BDQ settings quantise ordinary motion to flat grey, which is why BDQ
  looked blank to people) and + "2D stick, smoothed" (keypoints Gaussian-smoothed over time, sigma 2 frames). Both
  show "not measured yet": their attacker scores were never obtained.
- Harness: candidates `bdq_vis` (ppv bdq_fixed gained `gain` / `gap`, defaults unchanged) and `pose_smooth` (Pose
  `smooth`: people linked across keyframes, keypoints interpolated between detections instead of held for 4 frames,
  then smoothed; `ppv.anonymizers.interp_tracks`, unit-tested). ppv / privharness now pick CUDA, else Apple MPS, else
  CPU (`ppv.train.DEV`, `amp()`, `empty_cache()`); Keypoint R-CNN runs in full precision (torchvision roi_align has
  an autocast rule on CUDA only).
- KTH re-downloaded and decoded on the laptop (~/work/data/kth, 599 videos, 5.2 GB; harness set ~/work/harness/
  kth_ilic, 2,391 clips, plan trimmed to retrained attackers + the within protocol). The re-test of pose vs
  pose_smooth vs bdq_vis was started on the laptop but stopped: disguising the dataset alone (Keypoint R-CNN over
  ~70k frames on MPS) overloaded the machine. It needs a GPU VM (VM_RUNBOOK; ~1-2 h on one A100 for the three).
- Showcase server loads models only when a video is uploaded (RDEMO_WARM=1 to preload): browsing the prepared
  samples costs ~35 MB and no CPU.
