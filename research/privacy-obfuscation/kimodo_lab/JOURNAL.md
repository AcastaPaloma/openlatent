# Kimodo Identity Lab — journal

Newest last. Each wake-up appends what was checked, what changed, and what's next.

## 2026-11-17 (start)
- Branch `kimodo-synthetic`. Kimodo + SOMA-X cloned to scratchpad; local CPU venv works.
- SOMA-X `identity_model_type="soma"`: 128 shape PCs + bone-length scales; skinning 151 frames in 0.03 s on CPU.
  PC0 at +2.5 changes height 1.68 -> 1.92 m.
- Kimodo diffusion on laptop CPU: 13 s/clip (50 steps), 26 s (100 steps); MPS fails (float64). Text encoder is the
  blocker (Llama-3-8B, gated; user's token 403).
- VM: the A100 VM (A100), given by user. First SSH attempt timed out (booting?).

## 2026-11-17 ~03:10 local (VM clock 08:05)
- User chose the ungated Llama-3 mirror (unsloth/llama-3-8b-Instruct; all 4 shard sha256 == meta-llama's). VM-only.
- VM setup pitfalls fixed: venv with --system-site-packages broke (system sklearn vs numpy 2; transformers 5 vs
  peft) -> isolated venv with its own torch 2.7. Running python from ~/klab shadows the `kimodo` package (cd ~).
- BUG caught: LLM2Vec applies the Llama-3 chat template only if config._name_or_path == "meta-llama/Meta-Llama-3-8B-
  Instruct"; setup must not rewrite it (only adapter base path). Verified: embed weights identical to base, MNTP
  merged (q_proj max diff 0.012), supervised LoRA live (224 B matrices, max 0.05), template applied.
- Kimodo on A100: 48 motions / 102 s at 100 steps, 16.8 GB peak. 768 motions (16 people x 6 KTH actions x 4 takes x
  styled/plain) running; text cache 102 prompts.
- First generated motions look right (boxing guard, clapping, waving overhead, jog/run/walk). Caveat: jog vs run
  speed overlaps across samples (one 'jog' 12.7 m vs 'run' 6.5 m in 4.5 s) - like KTH's hardest pair.
- pipeline.sh queued in tmux `pipe`: build 6 variants -> attackers (bg) -> privharness screen x6 -> full search on full.
- Local: renderer (1.2-1.8 s/clip CPU), obfuscators incl. oracle silhouette + canonical stick (neutral-body
  retarget), attack.py (Tiny3D per variant/view/target).

## 2026-11-17 ~03:40 local (VM 08:13)
- Demo server + page written (`demo/`), privharness design grammar (Person -> Motion -> Disguise, violet=who,
  teal=what). Local API test: render + 7 disguises + attack in 1.7 s. Thumbnails now pre-rendered, cropped at a
  fixed scale (heights stay comparable), cached on disk.
- Stretch experiment written and queued (tmux `pipe2`): **Kimodo as the anonymiser** (`resynth.py`). Observed
  motion (persona's styled motion + habits + tempo + leg-length-scaled stride) -> keep root path every 3rd frame
  (+ both hands every 0.5 s) -> Kimodo regenerates on a neutral body. CPU smoke test: root error 5.9 cm (path) /
  2.3 cm (path+hands), 17.6 s/clip at 50 steps on CPU. Action text = true label (oracle), so utility is an upper
  bound; identity is the measurement.
- Kimodo's foot-skate post-processing needs the compiled motion_correction module: on the VM only. Laptop paths
  now skip it (`postprocess_available()`).
- TODO after pipe2: train/save rs_hands attackers for the demo; add live re-synth disguise to the demo (--kimodo).

## wake-up (VM 08:16)
- Generation 9/16 batches, on schedule (~103 s/batch). Pipelines `pipe`, `pipe2` waiting. GPU 18 GB, disk 11%.
- Local: 6 tests pass (incl. fixed-camera height cue); demo live-Kimodo on CPU verified (19.6 s/clip); re-synth
  button in demo verified (22 s). Thumbnail placeholders + label padding fixed.
- Nothing to refine until results exist.

## wake-up (VM 08:40) — first numbers
- Generation done (768 motions, 28 min). Build: full, body, style done (~3.3 min/variant, CPU); GPU idle meanwhile.
- `kimodo_full` validates in privharness (384 items, 288/96, no warnings), 2.2 GB/variant on the VM.
- Attacker smoke test (Tiny3D, full variant, held-out take, n=96):
  raw: identity 100% [100,100], action 77% [69,85]; canonical stick: identity 63.5% [54,73], action 85% [78,92].
  -> The canonical stick removes body + look exactly, yet manner (style + habit) still names the person 2/3 of the
     time. Action is *higher* on the stick than raw for this small CNN: raw clips carry per-clip nuisance (tint,
     camera) that 288 training clips can't average out.
- Honest caveat: the style bank is probably more distinctive than real gait ("limp", "elderly", "cautious on a
  slippery floor"). Real KTH canonical stick leaves ~30% identity (25 people, r3d). NEXT REFINEMENT: a
  `subtle` style bank / style-strength knob and calibrate synthetic identity strength against KTH leakage.

## wake-up (VM 08:57)
- Build done 08:48 (6 variants x 384 clips, ~20 min). Four jobs share the A100 (29 GB): attackers, harness profile
  of kimodo_full, resynth (43/384 rs_root, ~11 s/clip under contention -> ~2.3 h for both modes), subtle gen (6/8).
- Tiny3D on `full` (held-out take, n=96), identity / action %:
  raw 100/77, blur8 100/38, pixel8 99/73, motion8 70/85, silhouette 83/89, stick 75/-, stick_canon 63.5/85.
  Good: ordering is sensible; blur/pixelate protect nothing because clothing colours survive (same story as KTH,
  where blur kept ~85% of identity). Each removal step (silhouette -> stick -> canonical) only shaves identity.
  Bad: Tiny3D action on raw (77) < on disguises (85-89): weak RGB model + per-clip tint/camera nuisance with 288
  clips; the harness's action numbers (raw 84.4 in profile) are the reference for utility.
- Harness profile kimodo_full: action raw 84.4; cues person .91, posture .86, motion .86, colour .83.

## VM 09:10 — a leak in the canonical stick figure (mine, and probably ppv's)
- Demo check: Ash with style+habit off still had 26% attacker belief on the canonical stick. Cause: render_one put
  the canonical skeleton on the TRUE hips track (`jc - jc[:, :1] + j[:, :1]`), so with feet on the floor the hip
  height still encodes leg length. ppv's pose_canon does the same in 2D: CANON_TREE rebuilds limbs outward from the
  observed pelvis position, so pelvis height above the floor survives canonicalisation.
- HYPOTHESIS H-canon: pelvis anchoring leaks stature. Test: two obfuscators on every variant —
  `stick_canon` (neutral body on its own track: clean oracle) vs `stick_canon_hips` (anchored at true hips, ppv-like).
  Prediction: on `body` (only shape/bones differ) stick_canon ~ chance, stick_canon_hips clearly above.
- Fix: `fix_extras.py` recomputed skeleton extras for all 6 variants without re-rasterising (asserted recomputed
  true joints == rendered, < 0.05 px, on all 2304 clips). `full`'s earlier stick_canon numbers are the hips version
  -> relabelled; follow-up `pipeline4.sh` fills the missing cells after the main attacker run.
- Process slip: pipeline4's first wait used a pgrep pattern with a trailing space that never matched, so it started
  at once next to the running attacker (same results file). Caught within a minute, killed before it wrote any
  result; wait now anchored on the exact command line, relabel made idempotent.
- body variant, Tiny3D identity: raw 37.5, blur8 7.3 (chance 6.25), pixel8 36.5, motion8 46.9. Body alone is a weak
  RGB cue in identical clothes; blur removes it entirely.

## VM 09:12 — harness screen on kimodo_full vs KTH (privacy 0-100)
| disguise | synthetic full | KTH ilic |
|---|---:|---:|
| blur8 | 0 | 13 |
| down64 | 84 | 77 |
| personbox_black | 79 | 14 |
| motion_down32 | 49 | 76 |
| pose | 63 | 79 |
| pose_canon | 82 | 89 |
- personbox: KTH identity lives in the scene (each person filmed in their own backgrounds), so removing the person
  barely helps there; synthetic backgrounds are random per clip, so it helps a lot. The synthetic set isolates the
  confound KTH hides — a result in itself, but also a warning: "removing the person works" is not a portable claim.
- Motion-based disguises leak MORE on synthetic (motion maps, stick figures): consistent with the strong style bank
  being more distinctive than real gait. The subtle roster (pipe3) is the calibration check.
- Harness skeleton detector works on the renders (pose candidates screened). Profile identity cues: person 1.0,
  lowres .97, colour .87, body .33. Full search (evaluate shortlist incl. BDQ) now running for hours.

## VM 09:22 — second canonical leak: the camera
- `body` variant (only shape/bones differ; plain independent motions): Tiny3D identity raw 37.5, silhouette 68.8,
  stick 55.2, stick_canon (own track) 24.0 — a clean canonical figure should be at chance (6.25).
- Cause: the canonical figure was projected by the camera that pans with the TRUE body, whose stride scales with leg
  length; the neutral figure walks with the neutral stride, so it drifts across the frame at a rate set by the true
  body. Fix (canon_v2): the canonical figure gets its own camera following the neutral body. `stick_canon_hips`
  keeps the true camera and true hips (ppv-like, image-space). fix_extras re-run on all 9 datasets (6 + 3 subtle);
  pipeline4 relaunched to relabel full's first result as _hips and recompute every stick_canon cell.
- Lesson for real pipelines: any disguise drawn in image coordinates of the original video inherits the original
  camera motion and placement, which carry the subject's size. Canonicalising the skeleton is not enough; the
  frame of reference has to be canonicalised too.
- style variant (only Kimodo style differs): raw 10.4, blur8 5.2, silhouette 29.2. Tiny3D barely reads manner from
  RGB with per-clip tint; much better once appearance is removed (silhouette). Harness attackers are the reference.

## VM 09:23 — control passes
- Harness screen kimodo_none: identity 3.1% [0.0, 7.3] vs chance 6.25 on raw; privacy reported as undefined (null), action 93.75%. With every channel off, people are indistinguishable: the benchmark has no hidden identity channel.

## VM 09:37 — H-canon confirmed; calibration lines up with KTH
Tiny3D identity top-1 % (chance 6.25), held-out take:
| variant | silhouette | stick | stick_canon (v2 clean) | stick_canon_hips (ppv-like) |
|---|---:|---:|---:|---:|
| style (strong) | 29.2 | 39.6 | 39.6* | – |
| habit (strong) | 14.6 | 9.4 | 9.4* | – |
| subtle_full | 69.8 | 56.2 | 18.8 | 51.0 |
| subtle_style | 24.0 | 25.0 | 25.0 | 24.0 |
(* computed during the v2 switch; pipeline4 recomputes all main-variant stick_canon cells.)
- H-canon CONFIRMED on subtle_full: anchoring the canonical skeleton at the observed hips / true camera lifts
  identity from 18.8 [11.5, 26] to 51.0. ppv's pose_canon is the anchored kind -> its KTH privacy is likely
  overstated by an attacker that reads pelvis height and camera drift. Next: a pelvis/frame-normalised pose_canon for
  the real-data harness (ppv change; needs care to not break existing results — propose, don't silently change).
- Calibration: subtle roster under the ppv-like canonical stick: 51% with 16 people = 8.2x chance; real KTH
  pose_canon (r3d, harness) ~30% with 25 people = 7.5x chance. Different attacker families, so suggestive only,
  but the subtle roster is the realistic setting; the strong roster is a stress test.
- Kimodo style is a genuine identity channel even when subtle ("a little faster than usual"...): 25% on sticks.
- Post-hoc habits are WEAK for Tiny3D at 60x80 (stick 9.4, silhouette 14.6): +-10 deg lean / carry and +-12% tempo
  barely register. Harness screen on `habit` (bigger attackers, full res) will say whether it's the attacker or
  the channel.
- look: raw 93.8, blur8 92.7, pixel8 93.8 — colour survives blur/pixelation completely.
- harness screens done: full, none (control OK), body. Resynth rs_root 200/384 (~12.6 s/clip).

## VM 09:45 — taking H-canon to real data (pipe5)
- ppv `Pose(anchor=...)`: "observed" (default, unchanged behaviour of every earlier result), "fixed" (mid-hip at
  the frame centre, 55% height: joint angles only), "fixed_y" (detected x, fixed height: keeps the path/speed).
  privharness catalogue gains pose_canon_fixed / pose_canon_fixedy (new names; old ones untouched).
- pipe5: download KTH (~1 GB, project script), prepare, adapt (ilic split, as results/harness/kth_ilic), screen.
  Prediction: on KTH, pose_canon_fixed* privacy > pose_canon (0.89 screen privacy) at some utility cost (walking vs
  running loses trajectory with `fixed`; `fixed_y` should keep most of it).
- Remaining synthetic screens (look/habit/style) and the full search pick up the new candidates automatically.

## VM 09:57 — the clean H-canon result
`body` variant (only shape/bones differ), Tiny3D identity, chance 6.25:
  stick (true body) 55.2 | stick_canon_hips (ppv-like: true hips + true camera) 47.9 | stick_canon (own camera) 5.2
- Done properly, canonicalisation removes body identity completely (chance). Anchored like ppv's pose_canon, it
  removes almost none of it (48 vs 55). The leak is placement + camera framing, not limb lengths.
- full/stick_canon (v2) = 35.4: what remains is manner (style + habit), a genuine motion identity.
- KTH downloaded/prepared/adapted (09:43); its screen (with pose_canon_fixed/_fixedy) is running.

## VM 10:03 — calibration holds with the harness's own attackers
Harness screen privacy (utility), subtle roster vs real KTH vs strong roster:
| disguise | subtle | KTH | strong |
|---|---|---|---|
| pose | 79 (96) | 79 (98) | 63 (85) |
| pose_canon | 89 (73) | 89 (86) | 82 (72) |
| pose_canon_fixed | 93 (76) | pending | – |
| pose_canon_fixedy | 91 (73) | pending | – |
| motion_down32 | 36 (92) | 76 (86) | 49 (91) |
| personbox_black | 90 (68) | 14 (89) | 79 (57) |
- The subtle roster reproduces KTH's skeleton-disguise privacy exactly (79/79, 89/89): it is a calibrated stand-in
  for real identity leakage through motion; the strong roster is a stress test.
- Re-anchoring on synthetic: pose_canon_fixed 93 vs pose_canon 89 (leakage 11% -> 7%, ~1/3 less) at slightly
  HIGHER utility (76 vs 73). KTH numbers for the same pair are the real test (pipe5 screening now).
- Motion maps stay the outlier (36 synthetic vs 76 KTH): clean renders, no sensor noise or real background;
  synthetic motion maps carry crisp silhouettes. Known limitation of the renderer, worth a noise/compression
  nuisance next (H-noise).
- personbox again shows the KTH scene confound (14 on KTH vs 90 synthetic).

## VM 10:10 — H-noise queued (pipe6)
- Renderer realism option (`build --realism`): world-anchored wall/floor texture that slides with the pan (shows up
  in frame differences like KTH's camera motion), Gaussian sensor noise (sigma 1.5-4), JPEG round trip (q 40-80);
  all per clip, independent of identity. First try at texture amp 8-20 drowned the person in motion maps; toned down.
- pipe6: subtle roster, `full` only, with realism -> Tiny3D (raw, motion8, silhouette, stick_canon, _hips) -> screen.
  Target: motion_down32 privacy moves from 36 toward KTH's 76 while pose/pose_canon stay near 79/89.

## VM 10:12 — canonical-stick table complete (Tiny3D identity %, chance 6.25)
| variant | silhouette | stick | stick_canon (clean) | stick_canon_hips (ppv-like) |
|---|---:|---:|---:|---:|
| full | 83 | 75 | 35 | 64 |
| body | 69 | 55 | 5 | 48 |
| style | 29 | 40 | 40 | 40 |
| habit | 15 | 9 | 9 | 9 |
| look | 6 | 9 | 9 | 9 |
| none | 3 | 4 | 4 | 4 |
- Internally consistent: hip anchoring matters exactly where bodies differ (full, body) and nowhere else; style and
  habit survive any canonicalisation (they are motion); look and control sit at chance once appearance is gone.
- Demo refreshed with the new attackers (stick_canon v2 + stick_canon_hips for `full`). rs_root dataset done (384).

## VM 10:15 — H-noise, first read: not supported by Tiny3D
- subtlereal_full (Tiny3D identity %): raw 97.9, motion8 79.2 (subtle without realism: 76.0), silhouette 75.0,
  stick_canon 26.0, stick_canon_hips 45.8.
- Moving texture + noise + JPEG did not lower motion-map identity: the person's clothing still dominates frame
  differences. Harness motion_down32 (the calibration target) pending.
- Variance estimate for free: the oracle sticks don't see the realism layer, yet moved 18.8 -> 26.0 and 51.0 ->
  45.8 with new nuisance seeds. At n=96 test clips, expect +-5-7 points between equivalent runs; the CIs say the same.
  Claims in SUMMARY should only rest on gaps well beyond that (e.g. canon vs hips on body: 5 vs 48).

## VM 10:25 — demo evidence now tells the story
- Strong roster, harness, after the full-search re-screen: pose_canon_fixed 91 (77), pose_canon_fixedy 91 (77) vs
  pose_canon 82 (72): leakage halved at higher utility, with the reference attackers.
- Demo evidence: "What the lab found" (3 findings), Tiny3D cue grid, and a reference-attacker table (strong /
  subtle / subtle+realism / real KTH). collect.py overlays the VM KTH re-screen on the archived KTH screen as it
  finishes (same split and harness), so the KTH column fills in without waiting.
- GOAL.md status: 1-4 done; 5 has the cue table + screens + KTH comparison, full search (evaluate) running;
  6 done (offline + live Kimodo on CPU + live re-synthesis). Remaining: full-search report, rs_* results, KTH
  re-anchored numbers, write-up.

## VM 10:31 — H-noise SUPPORTED by the reference attackers (correcting the Tiny3D read)
Harness screen privacy (utility): subtle -> subtle+realism vs KTH
  motion_down32 36 (92) -> 70 (87) vs 76 (86) | blur8 1 (83) -> 12 (70) vs 13 (72) | pose 79 -> 83 vs 79 |
  pose_canon 89 (73) -> 84 (75) vs 89 (86) | pose_canon_fixed 93 (76) -> 93 (70) | _fixedy 91 -> 94 (75) |
  down64 84 -> 90 vs 77 | personbox_black 90 -> 83 vs 14
- Camera realism was the missing piece: subtle + realism sits within a few points of KTH on most disguises (the
  scene confound, personbox, stays different by construction). Tiny3D's motion8 (diff + 8x pixelation at 60x80)
  is a coarser view and did not show it — another reason to treat the harness as the reference.
- Re-anchored canonical sticks keep their ~10-point privacy lead over pose_canon on the calibrated roster.
- Recommended default synthetic setting from now on: subtle roster + --realism.
- KTH re-screen reproduces the archived pose_canon exactly (89.2 / 85.8); pose_canon_fixed on KTH pending.

## VM 10:45 — Kimodo as the anonymiser: path-only re-synthesis removes identity
rs_root (Tiny3D, n=96): identity raw 6.2, silhouette 8.3, stick 7.3, stick_canon 7.3 (chance 6.25); action 85-89.
- Regenerating each motion from its ground-plane path alone, on a neutral body, leaves no measurable identity even
  though the path keeps each person's stride length and tempo. Strongest privacy of any disguise tested tonight.
- CAVEAT (big): the action text is the true label (oracle recogniser). Utility is an upper bound; a deployment
  needs a recogniser upstream (clean canonical stick + Tiny3D gets 88% action here, so ~85-88% is plausible).
  And re-synthesis replaces the footage with a plausible motion, it does not preserve fine motion detail.
- rs_hands (path + hands every 0.5 s) at 150/384; its result tells how much identity rides on hand trajectories.

## VM 10:55 — real KTH does NOT confirm the re-anchoring fix (honest negative)
KTH ilic, harness screen (reproduces the archived pose_canon exactly):
  pose_canon        privacy 89.2, utility 85.8, identity probe 13.5 [10.7, 16.2]
  pose_canon_fixed  privacy 87.3, utility 82.3, identity probe 15.2 [12.5, 18.2]
  pose_canon_fixedy pending
- No measurable gain on real footage (intervals overlap; utility drops 3.5). The synthetic leak (5 vs 48 on
  body-only people, 89 -> 93 on the calibrated roster) does not show at the screen's resolution on KTH.
- Do NOT recommend switching pose_canon's default. The option stays opt-in.
- Candidate explanations: (a) H-zoom: KTH's camera distance/zoom changes across scenarios (d2 has zoom), so pelvis
  height in pixels is a poor stature cue; synthetic distance varied only +-4%. (b) keypoint jitter at 120x160 hides
  pelvis height. (c) what survives on KTH is mostly manner (style survives every canonicalisation here too).
- pipe7 tests (a): calibrated roster with +-25% camera distance. If the canon/fixed gap closes there, (a) explains
  KTH, and the fix matters only for fixed-geometry cameras (CCTV), which is still worth saying.
- rs_root attackers saved; demo re-synthesis switched to path-only to match what was measured. Live demo check:
  true-person belief 1.1% after re-synthesis (below chance), action mistaken jog->run.

## VM 10:58 — KTH pose_canon_fixedy: small gain in the predicted direction
  pose_canon_fixedy  privacy 91.9, utility 85.8 (= pose_canon), identity probe 11.2 [8.9, 13.5] vs 13.5 [10.7, 16.2]
- Fixing only the pelvis HEIGHT (the stature cue) while keeping the horizontal path gains ~2.7 privacy at identical
  utility; fixing x too (`fixed`) loses trajectory and utility and gains nothing. Direction matches H-canon, size is
  small, intervals overlap -> suggestive, not established.
- pipe8: full `privharness evaluate` of pose_canon_fixedy on KTH (several attacker families, worst case), compared
  with the archived raw/pose_canon evaluations copied in (same split + harness). That decides it.
- Updated reading of the earlier entry: "does not confirm" is right for `fixed`; for `fixedy` the screen leans yes.

## wake-up (VM 10:57) — no change
- pipe (full search: evaluating black + pose_canon_fixed), pipe2 (rs_hands 250/384), pipe7 (subtlezoom profiling), pipe8 (KTH fixedy evaluate). GPU 100%, 28 GB; disk 18%.

## wake-up (VM 11:17)
- resynth done (rs_root + rs_hands, 384 each); pipe2 now attacks rs_hands and screens both.
- H-zoom partial: subtlezoom_full motion_down32 76 (KTH 76 — exact), pose 89 (KTH 79), pose_canon 85 (KTH 89).
  Waiting for pose_canon_fixed/_fixedy under zoom.
- Full search on `full`: raw, black, pose_canon_fixed evaluated; pose_canon_down4 running.

## VM 11:25 — H-zoom rejected; H-range queued (pipe9)
Harness screen privacy (utility) [identity probe]:
  subtle+realism        pose_canon 84.1 (75.0) [20.8]  fixed 93.2 (70.3) [12.5]  fixedy 94.3 (75.0) [11.5]
  subtle+realism+zoom   pose_canon 85.2 (71.6) [19.8]  fixed 95.5 (76.1) [10.4]  fixedy 95.5 (73.1) [10.4]
  real KTH              pose_canon 89.2 (85.8) [13.5]  fixed 87.3 (82.3) [15.2]  fixedy 91.9 (85.8) [11.2]
- +-25% camera distance does NOT hide the anchoring leak (gap stays ~10 points). H-zoom rejected.
- Keypoint jitter is also not the explanation: the harness's pose candidates run the same Keypoint R-CNN on the
  renders, so detector noise is already in the synthetic numbers.
- Notice: KTH's canonical stick already leaks less identity (13.5) than the calibrated synthetic one (~20): there is
  less stature signal to remove on KTH. Next suspect, H-range: synthetic stature spread (shape PC0 sd 1.3 ~ 12 cm
  height SD) is wider than KTH's 25 adults (~9 cm mixed-sex at most). pipe9: same motions, shapes x0.6 (~7 cm SD).
  Prediction if H-range holds: pose_canon privacy rises toward ~89 and the fixedy gap shrinks toward ~3.

## VM 11:38 — re-synthesis: the constraints you keep are what leaks
Tiny3D identity % (chance 6.25), Kimodo re-synthesis on a neutral body:
| keeps | raw | silhouette | stick | stick_canon |
|---|---:|---:|---:|---:|
| path (rs_root) | 6.2 | 8.3 | 7.3 | 7.3 |
| path + hands every 0.5 s (rs_hands) | 28.1 | 51.0 | 47.9 | 47.9 |
- Sparse hand keyframes (position + orientation, twice a second) bring back half the identity: hand trajectories
  carry arm carriage, swing amplitude and manner (habit + style). Path-only is the safe setting; the demo uses it.
- Design rule for any constraint-based re-synthesis anonymiser: every constraint is a channel; measure each.
- rs harness screens running in pipe2; subtlenarrow (H-range) built, screening; full search at motion_down32.

## VM 11:57
- subtlenarrow (H-range) screen hit CUDA OOM at 11:48: GPU shared by the full search (2 parallel evaluations),
  KTH fixedy evaluation and the rs screens. My scheduling, not the code. Requeued (tmux pipe9b) to start when pipe2
  (rs screens) ends; the harness keeps screened candidates. Partial: pose 86.4, pose_canon 84.1 [20.8] — pose_canon
  privacy did NOT rise toward KTH's 89 with x0.6 stature spread so far (H-range not supported yet; wait for fixedy).
- rs_root harness screen done. KTH fixedy full evaluation in progress. Full search on `full`: at gray.
- Lesson: cap concurrent GPU jobs at ~3 on a 40 GB A100 when the harness runs parallel evaluations.

## VM 12:20 — H-range rejected; last try on the transfer gap: H-tilt (pipe10)
Harness screen privacy (utility) [identity probe]:
  zoom +-25%             pose_canon 85.2 (71.6) [19.8]   fixedy 95.5 (73.1) [10.4]   gap 10.3
  zoom + stature x0.6    pose_canon 84.1 (79.7) [20.8]   fixedy 94.3 (70.3) [11.5]   gap 10.2
  real KTH               pose_canon 89.2 (85.8) [13.5]   fixedy 91.9 (85.8) [11.2]   gap  2.7
- Halving the stature spread leaves the gap at ~10: H-range rejected. Neither zoom nor stature range explains why
  KTH shows ~3.
- Last candidate tonight, H-tilt: camera height 0.6-1.8 m, elevation -5..15 deg per clip (synthetic camera was
  always 1 m, 2-8 deg). Queued behind pipe2 (correct `tmux has-session -t` this time; pipe9b used `-s`, which is
  invalid, so it did not wait — it ran anyway without OOM). After H-tilt I stop chasing this gap and write it up
  as open, whatever the result.

## VM 12:40 — report drafted; tilt screen requeued behind the KTH evaluation
- subtletilt screen OOM'd again: KTH fixedy evaluate peaks >17 GB, the full search's two evaluations ~16 GB.
  Requeued (pipe10b) to start after pipe8 (KTH eval + report) ends.
- Harness on re-synthesised footage: rs_root identity 10.4 (chance 6.25; 99 on the original footage), action 88.5
  (oracle text); rs_hands identity 39.6, action 77.1. Agrees with Tiny3D.
- results/kimodo_lab/REPORT.md drafted (findings 1-6, mistakes caught, limits, compute/storage). To update with
  the KTH full evaluation, the full-search report and H-tilt.

## wake-up (VM 12:57)
- Full search now evaluating the learned obfuscators (bdq_down32/64). KTH fixedy evaluation ~half done.
- Demo env lived in the session scratchpad (cleared on reboot): added kimodo_lab/laptop_setup.sh (durable ~/.venvs/kimodo_lab, py-soma-x from PyPI, kimodo --no-deps without motion_correction), README + REPORT point to it. Not run, to avoid duplicating ~1 GB tonight.

## VM 13:20 — full search on kimodo_full (strong roster): harness recommends pose_canon_fixed
Full evaluation (retrained frame_r50 / r3d / skeleton attackers, worst case), utility | privacy | worst identity:
  pose_canon_fixed   95.4 | 83.3 | r3d 21.9 [14.6, 30.2]   <- best, privacy-first pick
  pose_canon_fixedy  96.9 | 80.0 | r3d 25.0 [16.7, 33.3]
  bdq_down64         76.9 | 71.1 | r3d 33.3 [24.0, 42.7]   (learned)
  pose_canon_down4   89.2 | 63.3 | r3d 40.6
  pose_canon         96.9 | 52.2 | r3d 51.0 [40.6, 60.4]
  pose               103  | 27.8 | r3d 74.0
  bdq_down32         92.3 | 18.9 | r3d 82.3                (learned)
- With fully trained attackers the anchoring leak is large and clear: 51 vs 22 (non-overlapping CIs) at equal
  utility. Re-anchoring also beats both learned BDQ obfuscators. Robustness re-attacks of pose_canon_fixed (seeds,
  24 epochs, DINOv2) now running in the search.
- Caveat stays: strong roster (stress test); the real-data verdict is the KTH full evaluation (pipe8, running).

## wake-up (VM 13:37)
- Full search: robustness re-attacks of pose_canon_fixed running (seeds 1/2 first, then 24-epoch, DINOv2). KTH fixedy evaluation: 10 attacker runs done.
- Demo overview screenshot saved to results/kimodo_lab/demo.jpg (88 KB) and linked from REPORT.md. Skipped a GIF export: it would download into ~/Downloads, which is not mine to do unasked.

## wake-up (VM 13:57) — waiting
- KTH fixedy evaluation 3h in (archived pose_canon eval took 223 min on a free GPU; shared now), 13 attacker trainings done. Robustness s1/s2 on pose_canon_fixed 40 min in. Tilt screen waits for the KTH eval.

## VM 14:17 — robustness: pose_canon_fixed holds across attacker seeds
- privacy (utility): original 83.3 (95.4), seed 1 85.6 (93.8), seed 2 80.0 (92.3). Worst-so-far ("certified" in harness terms: worst over the pick and its re-runs, not a guarantee) 80.0 / 92.3. 24-epoch and DINOv2 re-attacks running and may lower it.
- KTH fixedy evaluation: 15 attacker trainings done.

## VM 14:40 — KTH full evaluation: re-anchoring does NOT transfer (decisive negative)
Worst identity attacker (retrained r3d), pose_canon (archived) vs pose_canon_fixedy, 25 people (chance 4):
  within 30.4 [24.6, 36.9] vs 33.6 [27.7, 39.9] | cross_utility 21.3 vs 20.4 | hardest 17.6 vs 19.1 |
  cross_scenario 24.6 vs 26.1 | utility r2p1d 91.5 vs 92.0
- No protocol improves. The screen's +2.7 was noise. Synthetic finding stands for synthetic people (full search:
  51 vs 22), but it is not what carries identity through KTH's canonical sticks. Most plausible: manner of moving,
  which re-anchoring cannot touch (cf. style variant: 40% on every stick). Zoom and stature-spread explanations
  were tested and rejected; tilt still queued.
- Consequence: keep pose_canon's default; the harness's synthetic recommendation must not become a real-data one.
  REPORT finding 3 and the demo text corrected.
- privharness report failed on kth_ilic because the archived evaluations kept only result.json (no preds.npz for
  bootstrap); compared result.json summaries directly (same split/harness/scoring).
- Methodological lesson: the synthetic lab is good at generating and isolating hypotheses, and its calibrated roster
  matches KTH on screen privacy — but a mechanism that dominates in synthetic data can be irrelevant in real data.
  Real-data confirmation stays mandatory.

## VM 14:57 — H-tilt rejected; the transfer gap is written up as open
  + camera height 0.6-1.8 m / elevation -5..15: pose_canon 87.8 (80.3), fixed 97.8 (75.4), fixedy 95.6 (80.3)
- Gap ~8 (was ~10). Zoom, stature spread and camera height/tilt all leave the synthetic anchoring leak in place,
  yet KTH's full evaluation shows none. Stopping here as planned. Open question: what carries identity through
  KTH's canonical sticks — most plausibly manner of moving (untested on KTH; e.g. cross-action attacks on
  pose_canon could separate manner from placement).
- Full search on kimodo_full: DINOv2 re-attack done; waiting for the final report.

## VM 15:20 — GOAL.md met; quality push started
- Full search done (15:01). pose_canon_fixed robustness: s1 85.6, s2 80.0, e24 83.3 (89.2 utility), DINOv2 90.0
  -> certified (worst over 5) privacy 80.0, utility 89.2 on the strong synthetic roster. (Real KTH: no gain — see
  14:40.)
- GOAL.md status: 1 identity model ✓, 2 generator + text cache ✓, 3 renderer ✓ (+ realism/zoom/tilt options),
  4 synthetic KTH variants ✓ (+ subtle/calibrated rosters), 5 results ✓ (cue tables, harness screens, full search
  with learned BDQ, KTH comparison incl. a full real-data evaluation), 6 demo ✓ (offline + live Kimodo CPU +
  live re-synthesis). REPORT.md written.
- Quality push (pipe11): v2 calibrated benchmark, 24 people x 6 takes (n_test 288, 3x the CI resolution), subtle +
  realism + zoom; attackers on all 6 variants, harness screens on full/none/body. ~4 GPU-hours; resumable.

## wake-up (VM 15:37)
- v2 generation 10/20 batches, on schedule (~103 s/batch); build, attackers and screens follow in pipe11. Disk 20%.

## VM 16:20 — user redirect: open-set motions, disguises at trace level AND video level; v2 paused
- User: apply the filters to Kimodo-generated traces on very diverse, text-prompted movements. Chosen: both levels,
  compared; v2 paused (full/body rendered, style 32/864; resumable via pipeline11.sh).
- open_prompts.OPEN: 40 prompts (locomotion variants, sport, dance, combat, acrobatics, chores, gestures, affect).
  Generation: subtle roster, 24 people x 40 prompts x 2 takes = 1920 styled motions (tmux `open`, ~70 min).
- traces.py: persona 3D joints (body + habits + tempo; no camera) and neutral-body joints; filters raw, canon,
  smooth (sigma 4 frames), noise3cm, ends (6 end-effectors), path, canon_smooth_ends; temporal-CNN attacker;
  identity within-take and cross-prompt (1/3 of prompts held out), prompt within-take, TMR text->motion R@1/R@5.
  Video level next: render (realism + zoom), Tiny3D views, harness screen (its cross_utility = cross-prompt).
- BUG FOUND while writing traces.py: joint_names.json had SOMA's 78 public names (leading 'Root') but skin() returns
  77 joints, so every name lookup was shifted one joint distal. Affected: Tiny3D stick / stick_canon /
  stick_canon_hips drawings (still coherent stick figures, but e.g. thighs drawn from Spine1). NOT affected: harness
  pose candidates (own keypoint detector), full search, resynth, placement logic (index 0 = Hips, correct). The
  canon-vs-hips comparison is about placement and used the same drawing on both sides; absolute stick numbers are
  for the odd figure. Fixed (77 names; Body.joint_names), regression test added; re-attacking all stick cells into
  results/attack_fixnames (tmux `sticks`) to replace them.

## wake-up (VM 16:14)
- open generation 1/40 batches (108 s/batch, ~70 min). pipe12 queued behind it.
- Corrected stick re-attack, first cell: full/stick identity 71.9 [62.5, 80.2] vs 75.0 with shifted limbs (within run-to-run noise).

## VM 16:37 — corrected stick drawings: findings hold
Tiny3D identity % (stick / stick_canon / stick_canon_hips), corrected vs shifted-limb:
  full 71.9/39.6/64.6 (75/35/64) | body 55.2/5.2/38.5 (55/5/48) | style 41.7 x3 (40) | habit 12.5/12.5/16.7 (9)
  | look 5.2 (9) | none 7.3 (4)
- Headline anchoring number on body-only people: 5.2 vs 38.5 (was 48). Others within run-to-run noise. REPORT and
  demo text updated; demo stick attackers replaced with the corrected ones (attack_fixnames/models).
- Open generation 12/40.

## VM 16:58 — open-set QA (person 02, take 0)
- cartwheel fully inverted, push-ups and crawl on the floor (grounding holds with hands on the floor), salsa steps/sways. golf near-static at 1-in-20 frame sampling (fast swing), falls = stumble rather than a fall: Kimodo prompt adherence varies (its model card says so); TMR retrieval will quantify it. Generation 24/40.

## wake-up (VM 17:17)
- open generation 35/40 (~9 min left); pipe12 queued; monitor armed on its milestones and trace results.

## VM 17:33 — open set running; a repeated slip
- open generation done 17:24 (1920 motions), traces extracted 17:25. Reordered (pipeline12b): trace attackers on
  the GPU while the video renders on the CPU (561/1920 clips kept across the restart).
- Repeated slip: `pkill -f "<pattern>"` inside an ssh command also matches the remote shell running that command
  (its own command line contains the pattern) and kills the connection. Second time tonight. Use
  `ps -eo pid,args | grep "[p]attern"` and kill by pid, never pkill -f with a pattern present in the same command.
- First open-set number: raw 3D traces identify 24 people at 97.5% [96.5, 98.4] within-take (chance 4.2).

## VM 17:37 — open set, trace level, first numbers (24 people, 40 prompts; chance id 4.2, prompt 2.5)
- raw traces: identity within 97.5 [96.5, 98.4], identity on UNSEEN prompts 94.6 [92.8, 96.2], prompt 86.8.
  Identity in 3D motion is not tied to the movement: it transfers from cartwheels to sweeping.
- canonical retarget: identity within 16.4 [13.8, 18.5] — the neutral skeleton removes most of it.
- TMR utility: two integration bugs (CachedText not an nn.Module; then load_model(text_encoder=...) overwrote
  TMR's learned text head, which TMR keeps in `text_encoder` while the LLM goes in `raw_text_encoder`). Fixed by
  loading TMR the normal way; TMR failures no longer stop the grid; a retry pass (tmux tmrpass) runs after the grid.
- Video render 1000/1920 in parallel.

## VM 17:49 — open set, trace level: complete grid (24 people, 40 prompts, n_test 960)
| trace filter | identity (same prompts) | identity (unseen prompts) | prompt acc |
|---|---:|---:|---:|
| raw 3D joints | 97.5 | 94.6 | 86.8 |
| canonical retarget | 16.4 | 10.1 | 87.1 |
| temporal smoothing | 97.1 | 88.6 | 85.9 |
| 3 cm joint noise | 92.6 | 84.9 | 86.5 |
| 6 end-effectors | 61.9 | 45.4 | 86.8 |
| path only (hips on the floor) | 5.8 | 6.7 | 59.1 |
| canonical + smooth + end-effectors | 14.5 | 8.5 | 85.8 |
(chance: identity 4.2, prompt 2.5)
- Body identity dominates 3D traces: canonical retargeting alone removes ~85% of the leakage at no utility cost.
- Smoothing and noise are almost useless as privacy filters (identity averages out over 100 frames).
- End-effectors carry the movement fully (prompt 86.8 with 6 joints) but also the body (61.9).
- Path only: identity at chance, yet 59% of 40 prompts still recognisable (where/how fast someone moves).
- What survives canonicalisation is manner; it transfers poorly to unseen movements (10.1 / 8.5).
- TMR retrieval pending (retry pass now running with the fix).

## VM 17:52 — TMR zero-shot utility on traces (text->motion among 40 prompts, n 960)
  raw R@1 79.4 / R@5 92.7 | canon 82.5 / 94.2 | smooth 67.7 / 86.9 | noise3cm 23.4 / 52.5 | ends/path: n/a (needs
  the full skeleton)
- Canonical retargeting slightly IMPROVES zero-shot retrieval (TMR was trained on the canonical SOMA skeleton; our
  body shapes are out of its distribution) while removing ~85% of identity leakage: the clear winner at trace level.
- Noise: a retrained classifier keeps 86.5% of prompts, pretrained TMR drops to 23.4%. "Utility kept" depends on
  whether the consumer retrains on disguised data — report both when a disguise adds high-frequency jitter.
- Kimodo prompt adherence, measured: ~79% of generated motions are top-1 retrievable from their own text.

## wake-up (VM 17:57) — open set, video level started
- Tiny3D on rendered open-set video: raw identity 97.7 [96.7, 98.6], prompt 49.1 [46.0, 52.2] (traces: 97.5 / 86.8).
- Caveat for the trace-vs-video comparison: Tiny3D at 60x80 is a much weaker prompt recogniser than the trace TCN on 3D joints; part of the utility gap is real (2D, 120x160, no depth), part is the model. The harness screen on kimodo_open_full (bigger video models, cross-prompt protocol) is the fairer video-level reference; compare privacy at matched utility, not raw accuracies.

## VM 18:17 — open set, video level (Tiny3D, 24 people, 40 prompts, n_test 960)
| video disguise | identity | prompt |
|---|---:|---:|
| raw | 97.7 | 49.1 |
| blur8 | 95.7 | 21.8 |
| pixel8 | 97.3 | 50.4 |
| motion map | 39.3 | 63.3 |
| silhouette (oracle) | 48.7 | 70.5 |
| stick (true body) | 21.8 | 70.1 |
| stick_canon (oracle, own camera) | 6.2 | 73.5 |
| stick_canon_hips | pending | |
- Canonical stick: identity at chance AND the best prompt accuracy of any video view (the small CNN reads motion
  better without appearance). It is an oracle (ground-truth 3D joints on a neutral body); on real footage it
  needs accurate 3D pose — exactly where ppv's 2D pose_canon falls short on KTH.
- Blur is the worst trade-off: removes the movement (21.8) and keeps the person (95.7).
- Camera realism makes motion maps a decent disguise here (39.3 id at 63.3 prompt), consistent with H-noise.

## VM 18:21 — open-set video complete; REPORT section written
- stick_canon_hips on open-set video: identity 20.3, prompt 69.8 (vs own-camera canonical 6.2 / 73.5): the anchoring
  leak reappears across 40 diverse prompts.
- REPORT.md: new section "Open-set motions: filters on 3D traces vs on video" (table + 5 conclusions + caveats).
- Harness screen on kimodo_open_full running (fairer video utility; cross-prompt protocol).

## VM 18:37 — open-set video, harness screen (real 2D keypoint detector; privacy / utility kept)
  profile: raw prompt 60.9 (Tiny3D 49.1, traces 86.8), raw identity 98.6
  pose 92.7 / 79.4 | pose_canon 92.0 / 42.6 | pose_canon_down4 90.9 / 38.9 | _down8 92.8 / 27.7 |
  _down16 92.5 / 27.7 | _down32 92.1 / 21.1 | motion_down32 86.6 / 46.6 | personbox_black 94.4 / 32.8 |
  down64 92.0 / 6.2 | blur8 15.2 / 28.1 | gray 18.7 / 100
- With a REAL detector, the plain stick figure is the best deployable disguise on diverse motion: 92.7 privacy at
  79.4 utility.
- pose_canon (2D canonicalisation, tuned on KTH's upright actions) keeps the same privacy but HALVES utility on
  open-set motion: fixed on-screen limb lengths erase foreshortening, so crawling, push-ups, cartwheels and lying
  poses get distorted. 2D canonicalisation does not generalise beyond upright actions; only a 3D one (the oracle
  sticks: identity at chance, best utility) avoids this. Practical implication: for diverse footage prefer `pose`,
  or canonicalise in 3D (lift 2D keypoints to 3D first).
- 2D video loses movement detail for real (harness raw prompt 60.9 vs 86.8 on 3D traces), not only because the small
  CNN is weak.

## VM 18:38 — open set done; VM idle
- Re-anchored 2D canonical sticks on open set: fixed 96.8 / 39.1, fixedy 95.6 / 37.7 — highest privacy, same
  utility collapse as pose_canon. The plain `pose` stick (92.7 / 79.4) is the best deployable choice for diverse
  movement. REPORT open-set section updated; results collected (results/kimodo_lab).
- VM idle; v2 still paused. Waiting for the user's call on v2 / termination.

## 2026-11-17 VM 21:29 — learned obfuscators on the calibrated rosters (pipeline13)

Gap found while answering "do the learned methods work on Kimodo?": only bdq_down32/64 were ever evaluated, and only
on the strong roster (privacy 19 / 71; on real KTH x64 leaves identity at 11%). Learned masks never ran on Kimodo.
Started pipeline13: fully trained privharness evaluations of raw, bdq_down64, bdq_down32, taskmask_k25 (DINOv2 mask,
keep 25%, alpha 1, the p11 KTH config, where it failed: identity 96-97%), pose and motion_down32 on
kimodo_subtlereal_full (6 actions) and kimodo_open_full (40 prompts). Two GPU jobs at a time; about 3-4 h expected.
Hypothesis: learned pooling erases appearance but not manner/stature, so it leaks more on synthetic people than on KTH.

## 2026-11-18 VM 02:07 — pipeline13 done; VM idle

All 12 evaluations finished, both reports written; results pulled (2.3 MB, JSON/MD only) into
results/kimodo_lab/{subtlereal_full,open_full}. Hypothesis half wrong: on the six KTH actions learned pooling hides
synthetic people *better* than KTH people (bdq_down32 privacy 85.6 / utility 76.0; KTH leaves 38% leakage), and the
task mask, useless on KTH (97% identity), reaches privacy 81: KTH's per-person backgrounds explain its failure.
On the 40 open prompts no learned method beats the plain stick figure (65.2 / 71.9): bdq_down32 = fixed motion map
(70 / 42), task mask worst (55 / 32), bdq_down64 collapses (98 / 11). Correction logged: the screen's 92.7 for the
plain stick on open prompts overstated privacy; fully trained attackers give 65.2. REPORT.md updated.
