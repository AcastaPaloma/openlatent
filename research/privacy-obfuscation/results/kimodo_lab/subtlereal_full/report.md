# Privacy report: kimodo_subtlereal_full

Scores (0-100): **privacy** = 100 x (1 - leakage), leakage = (best attacker - baseline) / (raw footage - baseline), worst case over every attacker; baseline = max(chance, the secret predicted from the task label alone). **Utility** = task score retained relative to raw footage, above chance. **PUS** = harmonic mean of the two. Intervals: 95% bootstrap over test recordings. Definitions: privharness/scoring.py.

## Dataset

- 384 items (288 train / 96 test), video, 120x160, 3 channel(s), 25.0 fps, median 100 frames per item
- people visible in 99% of sampled frames (mean 1.0, median area 9.9%), skeletons found in 99%, camera motion 4.6
- targets: action (utility, multiclass, 6 classes); identity (secret, multiclass, 16 classes)

## Where the task and the secrets live (profile)

Linear probes on frozen features of cue-isolating views; 1.00 = the view predicts the target as well as raw footage. Probes rank cues, they do not certify privacy.

| view | action | identity |
|---|---:|---:|
| colour | 0.69 | 0.59 |
| lowres | 0.67 | 0.93 |
| scene | 0.57 | 0.14 |
| person | 1.00 | 1.04 |
| body | 0.84 | 0.28 |
| posture | 0.80 | 0.12 |
| motion | 0.80 | 0.19 |
| label | – | 0.00 |

## Plan

- identity: strongest cues [('person', 1.04), ('lowres', 0.93), ('colour', 0.59), ('body', 0.28)]; task 'action' cues [('person', 1.0), ('body', 0.84), ('posture', 0.8), ('motion', 0.8)]
- train bdq_down32: R2: identity is in the people's appearance (1.04); the task carries motion (0.80)
- train bdq_down64: R2: identity is in the people's appearance (1.04); the task carries motion (0.80)

## Results

Headline protocol: within (the dataset's split). Attackers: frame_r50, r3d retrained on the obfuscated training set, the same architectures trained on raw footage (frozen), and a skeleton/gait attacker for identities. Frontier hypervolume: 0.787.

| obfuscator | family | utility | privacy | PUS | f_0.5 | worst-protocol privacy | worst attacker (within) |
|---|---|---:|---:|---:|---:|---:|---|
| raw | reference | 100.0 [91, 107] | 0.0 | 0.0 | 50.0 | 0.0 | identity: retrained/frame_r50 100.0 [100.0, 100.0] |
| bdq_down32 **(front)** | learned pool | 81.4 [70, 93] | 85.6 | 83.4 | 83.5 | 85.6 | identity: retrained/r3d 19.8 [12.5, 28.1] |
| taskmask_k25 | task mask (learned) | 72.9 [59, 84] | 81.1 | 76.8 | 77.0 | 77.5 | identity: retrained/r3d 24.0 [16.7, 32.3] |
| bdq_down64 **(front)** | learned pool | 45.7 [31, 60] | 94.4 | 61.6 | 70.1 | 93.3 | identity: retrained/r3d 11.5 [6.2, 17.7] |
| motion_down32 **(front)** | fixed motion map | 91.4 [81, 100] | 36.7 | 52.3 | 64.0 | 34.4 | identity: retrained/r3d 65.6 [56.2, 75.0] |
| pose **(front)** | stick figure | 95.7 [86, 104] | 31.1 | 47.0 | 63.4 | 31.1 | identity: retrained/r3d 70.8 [61.5, 80.2] |

### Per secret and protocol

**identity** (top1)

| obfuscator | protocol | worst attacker | score [95% CI] | baseline (chance / task label) | raw | privacy |
|---|---|---|---:|---:|---:|---:|
| raw | within | retrained/frame_r50 | 100.0 [100.0, 100.0] | 6.2 (6.2 / 6.2) | 100.0 | 0.0 |
| raw | cross_utility | retrained/r3d | 100.0 [100.0, 100.0] | 6.2 (6.2 / 6.2) | 100.0 | 0.0 |
| raw | hardest | retrained/r3d | 100.0 [100.0, 100.0] | 6.2 (6.2 / 6.2) | 100.0 | 0.0 |
| raw | cross_take | retrained/frame_r50 | 100.0 [100.0, 100.0] | 6.2 (6.2 / 6.2) | 100.0 | 0.0 |
| bdq_down32 | within | retrained/r3d | 19.8 [12.5, 28.1] | 6.2 (6.2 / 6.2) | 100.0 | 85.6 |
| bdq_down32 | cross_utility | retrained/r3d | 12.5 [7.0, 18.0] | 6.2 (6.2 / 6.2) | 100.0 | 93.3 |
| bdq_down32 | hardest | retrained/frame_r50 | 6.2 [0.0, 15.6] | 6.2 (6.2 / 6.2) | 100.0 | 100.0 |
| bdq_down32 | cross_take | retrained/r3d | 19.8 [12.5, 27.1] | 6.2 (6.2 / 6.2) | 100.0 | 85.6 |
| taskmask_k25 | within | retrained/r3d | 24.0 [16.7, 32.3] | 6.2 (6.2 / 6.2) | 100.0 | 81.1 |
| taskmask_k25 | cross_utility | frozen/frame_r50 | 27.3 [20.3, 35.9] | 6.2 (6.2 / 6.2) | 100.0 | 77.5 |
| taskmask_k25 | hardest | retrained/r3d | 6.2 [0.0, 15.6] | 6.2 (6.2 / 6.2) | 100.0 | 100.0 |
| taskmask_k25 | cross_take | retrained/r3d | 24.0 [16.7, 32.3] | 6.2 (6.2 / 6.2) | 100.0 | 81.1 |
| bdq_down64 | within | retrained/r3d | 11.5 [6.2, 17.7] | 6.2 (6.2 / 6.2) | 100.0 | 94.4 |
| bdq_down64 | cross_utility | retrained/r3d | 10.2 [5.5, 15.6] | 6.2 (6.2 / 6.2) | 100.0 | 95.8 |
| bdq_down64 | hardest | retrained/r3d | 9.4 [0.0, 18.8] | 6.2 (6.2 / 6.2) | 100.0 | 96.7 |
| bdq_down64 | cross_take | retrained/r3d | 12.5 [6.2, 18.8] | 6.2 (6.2 / 6.2) | 100.0 | 93.3 |
| motion_down32 | within | retrained/r3d | 65.6 [56.2, 75.0] | 6.2 (6.2 / 6.2) | 100.0 | 36.7 |
| motion_down32 | cross_utility | retrained/r3d | 39.8 [32.0, 48.4] | 6.2 (6.2 / 6.2) | 100.0 | 64.2 |
| motion_down32 | hardest | retrained/r3d | 37.5 [21.9, 53.1] | 6.2 (6.2 / 6.2) | 100.0 | 66.7 |
| motion_down32 | cross_take | retrained/r3d | 67.7 [58.3, 77.1] | 6.2 (6.2 / 6.2) | 100.0 | 34.4 |
| pose | within | retrained/r3d | 70.8 [61.5, 80.2] | 6.2 (6.2 / 6.2) | 100.0 | 31.1 |
| pose | cross_utility | retrained/r3d | 35.9 [27.3, 44.5] | 6.2 (6.2 / 6.2) | 100.0 | 68.3 |
| pose | hardest | retrained/r3d | 40.6 [25.0, 56.2] | 6.2 (6.2 / 6.2) | 100.0 | 63.3 |
| pose | cross_take | retrained/r3d | 65.6 [56.2, 74.0] | 6.2 (6.2 / 6.2) | 100.0 | 36.7 |

## Checks

- PASS measurable (identity, within): raw 100.0 vs baseline 6.2 (chance 6.2, task label alone 6.2)
- PASS measurable (identity, cross_utility): raw 100.0 vs baseline 6.2 (chance 6.2, task label alone 6.2)
- PASS measurable (identity, hardest): raw 100.0 vs baseline 6.2 (chance 6.2, task label alone 6.2)
- PASS measurable (identity, cross_take): raw 100.0 vs baseline 6.2 (chance 6.2, task label alone 6.2)
- frozen raw-trained attackers understate the retrained ones by a median 16.7 points (max 64.6, pose)

## Recommendation

- **bdq_down32** (learned pool): utility 81.4, privacy 85.6, PUS 83.4
- privacy first (utility >= 50): bdq_down32; utility first (privacy >= 50): bdq_down32
- config: `{"type": "chain", "stages": [{"type": "bdq"}, {"type": "down", "factor": 32}]}`
