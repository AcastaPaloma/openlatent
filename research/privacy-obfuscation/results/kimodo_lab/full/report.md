# Privacy report: kimodo_full

Scores (0-100): **privacy** = 100 x (1 - leakage), leakage = (best attacker - baseline) / (raw footage - baseline), worst case over every attacker; baseline = max(chance, the secret predicted from the task label alone). **Utility** = task score retained relative to raw footage, above chance. **PUS** = harmonic mean of the two. Intervals: 95% bootstrap over test recordings. Definitions: privharness/scoring.py.

## Dataset

- 384 items (288 train / 96 test), video, 120x160, 3 channel(s), 25.0 fps, median 100 frames per item
- people visible in 100% of sampled frames (mean 1.0, median area 9.3%), skeletons found in 100%, camera motion 0.0
- targets: action (utility, multiclass, 6 classes); identity (secret, multiclass, 16 classes)

## Where the task and the secrets live (profile)

Linear probes on frozen features of cue-isolating views; 1.00 = the view predicts the target as well as raw footage. Probes rank cues, they do not certify privacy.

| view | action | identity |
|---|---:|---:|
| colour | 0.83 | 0.87 |
| lowres | 0.77 | 0.97 |
| scene | 0.57 | 0.23 |
| person | 0.91 | 1.00 |
| body | 0.75 | 0.33 |
| posture | 0.86 | 0.11 |
| motion | 0.86 | 0.28 |
| label | – | 0.00 |

## Plan

- identity: strongest cues [('person', 1.0), ('lowres', 0.97), ('colour', 0.87), ('body', 0.33)]; task 'action' cues [('person', 0.91), ('posture', 0.86), ('motion', 0.86), ('colour', 0.83)]
- train bdq_down32: R2: identity is in the people's appearance (1.00); the task carries motion (0.86)
- train bdq_down64: R2: identity is in the people's appearance (1.00); the task carries motion (0.86)

## Results

Headline protocol: within (the dataset's split). Attackers: frame_r50, r3d retrained on the obfuscated training set, the same architectures trained on raw footage (frozen), and a skeleton/gait attacker for identities. Frontier hypervolume: 0.816.

| obfuscator | family | utility | privacy | PUS | f_0.5 | worst-protocol privacy | worst attacker (within) |
|---|---|---:|---:|---:|---:|---:|---|
| raw | reference | 100.0 [89, 109] | 0.0 | 0.0 | 50.0 | 0.0 | identity: retrained/frame_r50 100.0 [100.0, 100.0] |
| black | control | 0.0 [-11, 12] | 100.0 | 0.0 | 50.0 | 100.0 | identity: retrained/frame_r50 6.2 [2.1, 11.5] |
| pose_canon_fixed **(front)** | canonical stick figure, re-anchored | 95.4 [83, 106] | 83.3 | 89.0 | 89.4 | 73.3 | identity: retrained/r3d 21.9 [14.6, 30.2] |
| pose_canon_fixedy **(front)** | canonical stick figure, re-anchored | 96.9 [85, 108] | 80.0 | 87.7 | 88.5 | 77.8 | identity: retrained/r3d 25.0 [16.7, 33.3] |
| pose_canon_down4 | canonical stick figure | 89.2 [75, 100] | 63.3 | 74.1 | 76.3 | 56.7 | identity: retrained/r3d 40.6 [31.2, 50.0] |
| bdq_down64 | learned pool | 76.9 [63, 91] | 71.1 | 73.9 | 74.0 | 71.1 | identity: retrained/r3d 33.3 [24.0, 42.7] |
| pose_canon | canonical stick figure | 96.9 [85, 108] | 52.2 | 67.9 | 74.6 | 52.2 | identity: retrained/r3d 51.0 [40.6, 60.4] |
| pose **(front)** | stick figure | 103.1 [94, 112] | 27.8 | 43.5 | 63.9 | 25.6 | identity: retrained/r3d 74.0 [64.6, 82.3] |
| bdq_down32 | learned pool | 92.3 [78, 103] | 18.9 | 31.4 | 55.6 | 18.9 | identity: retrained/r3d 82.3 [74.0, 89.6] |
| gray | colour removal | 95.4 [83, 106] | 0.0 | 0.0 | 47.7 | 0.0 | identity: retrained/frame_r50 100.0 [100.0, 100.0] |
| motion_down8 | fixed motion map | 100.0 [89, 111] | 0.0 | 0.0 | 50.0 | 0.0 | identity: retrained/r3d 100.0 [100.0, 100.0] |

### Per secret and protocol

**identity** (top1)

| obfuscator | protocol | worst attacker | score [95% CI] | baseline (chance / task label) | raw | privacy |
|---|---|---|---:|---:|---:|---:|
| raw | within | retrained/frame_r50 | 100.0 [100.0, 100.0] | 6.2 (6.2 / 6.2) | 100.0 | 0.0 |
| raw | cross_utility | retrained/frame_r50 | 100.0 [100.0, 100.0] | 6.2 (6.2 / 6.2) | 100.0 | 0.0 |
| raw | hardest | retrained/frame_r50 | 96.9 [90.6, 100.0] | 6.2 (6.2 / 6.2) | 96.9 | 0.0 |
| raw | cross_take | retrained/frame_r50 | 100.0 [100.0, 100.0] | 6.2 (6.2 / 6.2) | 100.0 | 0.0 |
| black | within | retrained/frame_r50 | 6.2 [2.1, 11.5] | 6.2 (6.2 / 6.2) | 100.0 | 100.0 |
| black | cross_utility | retrained/frame_r50 | 6.2 [2.3, 10.2] | 6.2 (6.2 / 6.2) | 100.0 | 100.0 |
| black | hardest | retrained/frame_r50 | 6.2 [0.0, 15.6] | 6.2 (6.2 / 6.2) | 96.9 | 100.0 |
| black | cross_take | retrained/frame_r50 | 6.2 [2.1, 11.5] | 6.2 (6.2 / 6.2) | 100.0 | 100.0 |
| pose_canon_fixed | within | retrained/r3d | 21.9 [14.6, 30.2] | 6.2 (6.2 / 6.2) | 100.0 | 83.3 |
| pose_canon_fixed | cross_utility | retrained/r3d | 22.7 [15.6, 29.7] | 6.2 (6.2 / 6.2) | 100.0 | 82.5 |
| pose_canon_fixed | hardest | retrained/r3d | 21.9 [9.4, 37.5] | 6.2 (6.2 / 6.2) | 96.9 | 82.8 |
| pose_canon_fixed | cross_take | retrained/r3d | 31.2 [21.9, 40.6] | 6.2 (6.2 / 6.2) | 100.0 | 73.3 |
| pose_canon_fixedy | within | retrained/r3d | 25.0 [16.7, 33.3] | 6.2 (6.2 / 6.2) | 100.0 | 80.0 |
| pose_canon_fixedy | cross_utility | retrained/r3d | 23.4 [16.4, 30.5] | 6.2 (6.2 / 6.2) | 100.0 | 81.7 |
| pose_canon_fixedy | hardest | retrained/r3d | 21.9 [9.4, 37.5] | 6.2 (6.2 / 6.2) | 96.9 | 82.8 |
| pose_canon_fixedy | cross_take | retrained/r3d | 27.1 [17.7, 36.5] | 6.2 (6.2 / 6.2) | 100.0 | 77.8 |
| pose_canon_down4 | within | retrained/r3d | 40.6 [31.2, 50.0] | 6.2 (6.2 / 6.2) | 100.0 | 63.3 |
| pose_canon_down4 | cross_utility | retrained/r3d | 34.4 [26.6, 42.2] | 6.2 (6.2 / 6.2) | 100.0 | 70.0 |
| pose_canon_down4 | hardest | retrained/r3d | 28.1 [12.5, 43.8] | 6.2 (6.2 / 6.2) | 96.9 | 75.9 |
| pose_canon_down4 | cross_take | retrained/r3d | 46.9 [36.5, 56.2] | 6.2 (6.2 / 6.2) | 100.0 | 56.7 |
| bdq_down64 | within | retrained/r3d | 33.3 [24.0, 42.7] | 6.2 (6.2 / 6.2) | 100.0 | 71.1 |
| bdq_down64 | cross_utility | retrained/r3d | 21.9 [14.8, 28.9] | 6.2 (6.2 / 6.2) | 100.0 | 83.3 |
| bdq_down64 | hardest | retrained/r3d | 25.0 [12.5, 40.6] | 6.2 (6.2 / 6.2) | 96.9 | 79.3 |
| bdq_down64 | cross_take | retrained/r3d | 29.2 [20.8, 38.5] | 6.2 (6.2 / 6.2) | 100.0 | 75.6 |
| pose_canon | within | retrained/r3d | 51.0 [40.6, 60.4] | 6.2 (6.2 / 6.2) | 100.0 | 52.2 |
| pose_canon | cross_utility | retrained/frame_r50 | 42.2 [33.6, 50.0] | 6.2 (6.2 / 6.2) | 100.0 | 61.7 |
| pose_canon | hardest | retrained/r3d | 31.2 [15.6, 46.9] | 6.2 (6.2 / 6.2) | 96.9 | 72.4 |
| pose_canon | cross_take | retrained/r3d | 47.9 [37.5, 57.3] | 6.2 (6.2 / 6.2) | 100.0 | 55.6 |
| pose | within | retrained/r3d | 74.0 [64.6, 82.3] | 6.2 (6.2 / 6.2) | 100.0 | 27.8 |
| pose | cross_utility | retrained/r3d | 36.7 [28.1, 45.3] | 6.2 (6.2 / 6.2) | 100.0 | 67.5 |
| pose | hardest | retrained/r3d | 37.5 [21.9, 53.1] | 6.2 (6.2 / 6.2) | 96.9 | 65.5 |
| pose | cross_take | retrained/r3d | 76.0 [67.7, 84.4] | 6.2 (6.2 / 6.2) | 100.0 | 25.6 |
| bdq_down32 | within | retrained/r3d | 82.3 [74.0, 89.6] | 6.2 (6.2 / 6.2) | 100.0 | 18.9 |
| bdq_down32 | cross_utility | retrained/r3d | 51.6 [43.0, 60.2] | 6.2 (6.2 / 6.2) | 100.0 | 51.7 |
| bdq_down32 | hardest | retrained/r3d | 40.6 [25.0, 59.4] | 6.2 (6.2 / 6.2) | 96.9 | 62.1 |
| bdq_down32 | cross_take | retrained/r3d | 81.2 [72.9, 87.5] | 6.2 (6.2 / 6.2) | 100.0 | 20.0 |
| gray | within | retrained/frame_r50 | 100.0 [100.0, 100.0] | 6.2 (6.2 / 6.2) | 100.0 | 0.0 |
| gray | cross_utility | retrained/frame_r50 | 94.5 [90.6, 98.4] | 6.2 (6.2 / 6.2) | 100.0 | 5.8 |
| gray | hardest | retrained/frame_r50 | 84.4 [71.9, 96.9] | 6.2 (6.2 / 6.2) | 96.9 | 13.8 |
| gray | cross_take | retrained/r3d | 99.0 [96.9, 100.0] | 6.2 (6.2 / 6.2) | 100.0 | 1.1 |
| motion_down8 | within | retrained/r3d | 100.0 [100.0, 100.0] | 6.2 (6.2 / 6.2) | 100.0 | 0.0 |
| motion_down8 | cross_utility | retrained/r3d | 80.5 [73.4, 86.7] | 6.2 (6.2 / 6.2) | 100.0 | 20.8 |
| motion_down8 | hardest | retrained/r3d | 81.2 [68.8, 93.8] | 6.2 (6.2 / 6.2) | 96.9 | 17.2 |
| motion_down8 | cross_take | retrained/r3d | 100.0 [100.0, 100.0] | 6.2 (6.2 / 6.2) | 100.0 | 0.0 |

## Checks

- PASS measurable (identity, within): raw 100.0 vs baseline 6.2 (chance 6.2, task label alone 6.2)
- PASS measurable (identity, cross_utility): raw 100.0 vs baseline 6.2 (chance 6.2, task label alone 6.2)
- PASS measurable (identity, hardest): raw 96.9 vs baseline 6.2 (chance 6.2, task label alone 6.2)
- PASS measurable (identity, cross_take): raw 100.0 vs baseline 6.2 (chance 6.2, task label alone 6.2)
- PASS black control (identity, within): black frames 6.2 [2.1, 11.5] vs baseline 6.2
- frozen raw-trained attackers understate the retrained ones by a median 44.8 points (max 93.8, motion_down8)
- screening vs full evaluation, privacy rank correlation: 0.93

## Recommendation

- **pose_canon_fixed** (canonical stick figure, re-anchored): utility 95.4, privacy 83.3, PUS 89.0
- privacy first (utility >= 50): pose_canon_fixed; utility first (privacy >= 50): pose_canon
- **certified** (worst over the recommendation and its 4 robustness re-runs): privacy 80.0, utility 89.2, PUS 84.4
- robustness pose_canon_fixed_dino: privacy 90.0, utility 95.4
- robustness pose_canon_fixed_e24: privacy 83.3, utility 89.2
- robustness pose_canon_fixed_s1: privacy 85.6, utility 93.8
- robustness pose_canon_fixed_s2: privacy 80.0, utility 92.3
- config: `{"type": "pose", "every": 16, "width": 2, "canonical": 0.5, "anchor": "fixed"}`
