# Privacy report: kimodo_open_full

Scores (0-100): **privacy** = 100 x (1 - leakage), leakage = (best attacker - baseline) / (raw footage - baseline), worst case over every attacker; baseline = max(chance, the secret predicted from the task label alone). **Utility** = task score retained relative to raw footage, above chance. **PUS** = harmonic mean of the two. Intervals: 95% bootstrap over test recordings. Definitions: privharness/scoring.py.

## Dataset

- 1920 items (960 train / 960 test), video, 120x160, 3 channel(s), 25.0 fps, median 100 frames per item
- people visible in 97% of sampled frames (mean 1.0, median area 9.1%), skeletons found in 98%, camera motion 3.0
- targets: action (utility, multiclass, 40 classes); identity (secret, multiclass, 24 classes)

## Where the task and the secrets live (profile)

Linear probes on frozen features of cue-isolating views; 1.00 = the view predicts the target as well as raw footage. Probes rank cues, they do not certify privacy.

| view | action | identity |
|---|---:|---:|
| colour | 0.32 | 0.52 |
| lowres | 0.32 | 0.81 |
| scene | 0.33 | 0.08 |
| person | 0.92 | 0.99 |
| body | 0.78 | 0.20 |
| posture | 0.75 | 0.08 |
| motion | 0.58 | 0.06 |
| label | – | 0.00 |

## Plan

- identity: strongest cues [('person', 0.99), ('lowres', 0.81), ('colour', 0.52), ('body', 0.2)]; task 'action' cues [('person', 0.92), ('body', 0.78), ('posture', 0.75), ('motion', 0.58)]
- train bdq_down32: R2: identity is in the people's appearance (0.99); the task carries motion (0.58)
- train bdq_down64: R2: identity is in the people's appearance (0.99); the task carries motion (0.58)

## Results

Headline protocol: within (the dataset's split). Attackers: frame_r50, r3d retrained on the obfuscated training set, the same architectures trained on raw footage (frozen), and a skeleton/gait attacker for identities. Frontier hypervolume: 0.715.

| obfuscator | family | utility | privacy | PUS | f_0.5 | worst-protocol privacy | worst attacker (within) |
|---|---|---:|---:|---:|---:|---:|---|
| raw | reference | 100.0 [96, 104] | 0.0 | 0.0 | 50.0 | 0.0 | identity: retrained/frame_r50 99.9 [99.7, 100.0] |
| pose **(front)** | stick figure | 100.5 [97, 105] | 65.2 | 78.9 | 82.6 | 64.2 | identity: retrained/r3d 37.5 [34.3, 40.6] |
| bdq_down32 **(front)** | learned pool | 56.6 [52, 61] | 70.2 | 62.6 | 63.4 | 66.8 | identity: retrained/r3d 32.7 [29.8, 35.5] |
| motion_down32 | fixed motion map | 55.8 [52, 60] | 68.3 | 61.4 | 62.1 | 67.2 | identity: retrained/r3d 34.5 [31.6, 37.5] |
| taskmask_k25 | task mask (learned) | 41.9 [38, 46] | 55.4 | 47.7 | 48.7 | 45.8 | identity: retrained/r3d 46.9 [43.8, 49.9] |
| bdq_down64 **(front)** | learned pool | 12.2 [10, 15] | 98.4 | 21.7 | 55.3 | 98.4 | identity: retrained/r3d 5.7 [4.3, 7.3] |

### Per secret and protocol

**identity** (top1)

| obfuscator | protocol | worst attacker | score [95% CI] | baseline (chance / task label) | raw | privacy |
|---|---|---|---:|---:|---:|---:|
| raw | within | retrained/frame_r50 | 99.9 [99.7, 100.0] | 4.2 (4.2 / 4.2) | 99.9 | 0.0 |
| raw | cross_utility | retrained/frame_r50 | 100.0 [100.0, 100.0] | 4.2 (4.2 / 4.2) | 100.0 | 0.0 |
| raw | hardest | retrained/frame_r50 | 100.0 [100.0, 100.0] | 4.2 (4.2 / 4.2) | 100.0 | 0.0 |
| raw | cross_take | retrained/frame_r50 | 100.0 [100.0, 100.0] | 4.2 (4.2 / 4.2) | 100.0 | 0.0 |
| pose | within | retrained/r3d | 37.5 [34.3, 40.6] | 4.2 (4.2 / 4.2) | 99.9 | 65.2 |
| pose | cross_utility | retrained/r3d | 36.6 [32.9, 40.5] | 4.2 (4.2 / 4.2) | 100.0 | 66.1 |
| pose | hardest | retrained/r3d | 29.2 [24.1, 33.9] | 4.2 (4.2 / 4.2) | 100.0 | 73.9 |
| pose | cross_take | retrained/r3d | 38.4 [35.3, 41.7] | 4.2 (4.2 / 4.2) | 100.0 | 64.2 |
| bdq_down32 | within | retrained/r3d | 32.7 [29.8, 35.5] | 4.2 (4.2 / 4.2) | 99.9 | 70.2 |
| bdq_down32 | cross_utility | retrained/r3d | 36.0 [32.4, 39.4] | 4.2 (4.2 / 4.2) | 100.0 | 66.8 |
| bdq_down32 | hardest | retrained/r3d | 27.1 [22.3, 31.8] | 4.2 (4.2 / 4.2) | 100.0 | 76.1 |
| bdq_down32 | cross_take | retrained/r3d | 31.7 [28.7, 34.7] | 4.2 (4.2 / 4.2) | 100.0 | 71.3 |
| motion_down32 | within | retrained/r3d | 34.5 [31.6, 37.5] | 4.2 (4.2 / 4.2) | 99.9 | 68.3 |
| motion_down32 | cross_utility | retrained/r3d | 35.6 [32.1, 39.0] | 4.2 (4.2 / 4.2) | 100.0 | 67.2 |
| motion_down32 | hardest | retrained/r3d | 28.9 [24.4, 33.9] | 4.2 (4.2 / 4.2) | 100.0 | 74.2 |
| motion_down32 | cross_take | retrained/r3d | 32.9 [30.0, 35.8] | 4.2 (4.2 / 4.2) | 100.0 | 70.0 |
| taskmask_k25 | within | retrained/r3d | 46.9 [43.8, 49.9] | 4.2 (4.2 / 4.2) | 99.9 | 55.4 |
| taskmask_k25 | cross_utility | retrained/r3d | 56.1 [52.2, 59.8] | 4.2 (4.2 / 4.2) | 100.0 | 45.8 |
| taskmask_k25 | hardest | retrained/r3d | 36.9 [32.1, 42.0] | 4.2 (4.2 / 4.2) | 100.0 | 65.8 |
| taskmask_k25 | cross_take | retrained/r3d | 47.3 [44.3, 50.2] | 4.2 (4.2 / 4.2) | 100.0 | 55.0 |
| bdq_down64 | within | retrained/r3d | 5.7 [4.3, 7.3] | 4.2 (4.2 / 4.2) | 99.9 | 98.4 |
| bdq_down64 | cross_utility | retrained/r3d | 5.1 [3.4, 6.7] | 4.2 (4.2 / 4.2) | 100.0 | 99.1 |
| bdq_down64 | hardest | retrained/frame_r50 | 5.4 [3.0, 7.7] | 4.2 (4.2 / 4.2) | 100.0 | 98.8 |
| bdq_down64 | cross_take | retrained/frame_r50 | 4.4 [3.1, 5.6] | 4.2 (4.2 / 4.2) | 100.0 | 99.8 |

## Checks

- PASS measurable (identity, within): raw 99.9 vs baseline 4.2 (chance 4.2, task label alone 4.2)
- PASS measurable (identity, cross_utility): raw 100.0 vs baseline 4.2 (chance 4.2, task label alone 4.2)
- PASS measurable (identity, hardest): raw 100.0 vs baseline 4.2 (chance 4.2, task label alone 4.2)
- PASS measurable (identity, cross_take): raw 100.0 vs baseline 4.2 (chance 4.2, task label alone 4.2)
- frozen raw-trained attackers understate the retrained ones by a median 28.5 points (max 33.3, pose)

## Recommendation

- **pose** (stick figure): utility 100.5, privacy 65.2, PUS 78.9
- privacy first (utility >= 50): bdq_down32; utility first (privacy >= 50): pose
- config: `{"type": "pose", "every": 4, "width": 2}`
