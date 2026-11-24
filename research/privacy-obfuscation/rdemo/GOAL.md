# Robust demo: goal (set 2026-11-24, branch `claude/robust-demo`, from `kimodo-synthetic`)

## The demo

Someone uploads a video. In real time it is processed and obfuscated by our best method, robustly: the result does
not depend on where the camera stood (any angle, height or distance) or on the room. Next to it, every attacker we
have tries to say who is in it, and none does better than guessing, while the action stays recognisable.

## Done means all of these exist and are checked

1. **Multi-view benchmark** (`rdemo/scenes.py`, `rdemo/build.py`): Kimodo people filmed from any camera
   (azimuth 0-360, elevation -5 to 55 deg, 3-7 m) in random rooms; a cross-view split (train on KTH-like views, test
   on novel ones); an own-room split (room = identity, the KTH / Charades confound); a no-identity control.
2. **Multi-person benchmark** (`mp`): 2-3 people per scene, each with their own action; secret = who is present.
3. **View-free 3D stick figure** (`rdemo/skel.py`): one canonicaliser and renderer shared by ground truth and real
   perception: template bones, stride rescaled, feet on the floor, one canonical yaw, a fixed virtual camera, no
   background. Ground truth gives the upper bound (`canon3d_gt`).
4. **Real perception** (`rdemo/perceive.py`, next): multi-person 2D keypoints + tracking (rtmlib), 2D->3D lifting
   (VideoPose3D), DepthPro2 for metric root depth and the floor plane (gravity), into the same canonicaliser
   (`canon3d_lift`). Measured against ground truth on the synthetic sets, by camera elevation.
5. **Fully trained attacks** (privharness evaluate: retrained frame ResNet-50 + R3D-18, frozen attackers, skeleton
   attacker) on every arm, plus a trace attacker on released 3D joints (the strongest reader of movement style).
6. **Real footage**: KTH and Charades with the deployable arm, compared with earlier results in `results/harness/`.
7. **Demo** (`rdemo/demo/`): upload -> perception -> obfuscation -> attack panel, near real time on one GPU.

## Status (2026-11-24 16:15 UTC; numbers in JOURNAL.md)

| item | state |
|---|---|
| 1 multi-view benchmark | done: mv_random / mv_cross / mv_ownroom / mv_none rendered and evaluated (raw, 3D stick, baselines); control at chance |
| 2 multi-person benchmark | done: mp, 7 arms + re-performance (oracle and predicted actions) |
| 3 view-free 3D stick | done; angle- and room-robust for the task (cross-view action 90.6 vs 2D stick 38.7) but NOT private: movement style (3D-joint attacker 86.6%) |
| 3b release = Kimodo re-performance (`resynth.py`) | done on synthetic sets: identity 10.6-12.5% (chance 6.2), action 91.7 (above raw 84.9); predicted actions 11.8% / 86.3 |
| 4 real perception (`perceive.py`) | done: 99.6% of people found from any angle, 1.3 s per 4 s clip; fused gravity (body axis + DepthPro2 floor); 20 cm canonical error on synthetic, gravity worst from high cameras |
| 5 attacks incl. 3D-joint attacker (`traceattack.py`) | done: mv_random and KTH |
| 6 real footage | KTH done: release at chance for every attacker (video 5.6, joints 3.2; chance 4.0) with action 82.9 (raw 94.4); Charades done: stick U 34 / P 89 (room removed; object actions lost), BDQ leaks homes (P 35) |
| 7 demo (`demo/server.py`) | running on the A100 (localhost only): upload -> original / real-motion stick / release + measured attack table (KTH block first); 1.45x real time on a free A100 |
| open | open-vocabulary actions (TMR needs the Llama-3 text encoder: user decision); KTH running clips lose the person (window not centred); Charades |

## Arms (round 1)

| arm | what | role |
|---|---|---|
| raw | the rendered video | leakage and utility reference |
| blur8, pose, pose_canon, bdq_down32 | earlier best methods (2D stick, 2D canonical stick, learned BDQ pool) | baselines |
| canon3d_gt | view-free 3D stick from true joints | upper bound for the real pipeline |
| canon3d_gt_trueview | same skeleton, true camera | how much view normalisation buys |

## Known from earlier work (kimodo_lab/JOURNAL.md, results/kimodo_lab/FINDINGS.md)

- Movement style survived every stick figure (~42% identified); only Kimodo re-synthesis removed it (synthetic,
  oracle action prompt). So `canon3d_*` is expected to leak style; the next arms target that.
- 2D canonicalisation halves utility on diverse motion; 3D canonicalisation (oracle) did not.
- KTH identity is partly the room: anything keeping background is judged on room recognition.

## Hardware (the only two hosts)

| host | GPUs | role |
|---|---|---|
| ubuntu@150.136.88.221 | 1x A100 40 GB, 30 vCPU, 216 GB RAM, 497 GB disk | Kimodo generation, perception (DepthPro2, lifting), mp set + evals (2 at a time), demo server |
| ubuntu@68.209.104.179 | 4x RTX A6000 48 GB, 56 vCPU, 393 GB RAM, 993 GB disk | rendering (50 workers), mv sets + evals (4 at a time), KTH / Charades |

Layout on both: code `~/openlatent/research/privacy-obfuscation` (rsync from the laptop, `kimodo_lab/sync.sh`),
Kimodo + SOMA-X venv `~/klab/venv` (no Llama: prompts come from the cached text embeddings), motions `~/klab/gen`,
datasets `~/klab/rd`, logs and results `~/klab/results`, perception venv `~/percep/venv` (A100).

## Rules

- Headline privacy = worst attacker retrained on the obfuscated data. Never "anonymous"; say "against the attackers
  tried".
- Bad results reported as prominently as good ones. Synthetic wins must be confirmed on real footage.
- Licences: DepthPro2 (Apple AMLR) and VideoPose3D (CC BY-NC) are research-only; Kimodo weights are open for
  commercial use. A commercial demo would need other perception models.
- Long jobs run in tmux; every stage resumes from its outputs.
