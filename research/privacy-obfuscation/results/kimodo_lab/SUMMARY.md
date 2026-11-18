# Kimodo Identity Lab — results

Synthetic KTH: 16 personas x 6 KTH actions x 4 takes (3 train / 1 test), 120x160 RGB, 25 fps, 4 s clips.
Variants differ in which identity channel varies between people (see kimodo_lab/GOAL.md).

## A. How identifiable is each channel on raw footage (harness screen, identity top-1 %)

| variant | identity % [95% CI] | chance % | action % |
|---|---:|---:|---:|
| all cues | 99.0 [96.9, 100.0] | 6.2 | 84.4 |
| body only | 34.4 [26.0, 43.8] | 6.2 | 95.8 |
| style only | 30.2 [20.8, 39.6] | 6.2 | 84.4 |
| habit only | 18.8 [11.5, 27.1] | 6.2 | 89.6 |
| look only | 97.9 [94.8, 100.0] | 6.2 | 96.9 |
| no cue (control) | 3.1 [0.0, 7.3] | 6.2 | 93.8 |
| Kimodo re-synth: path | 10.4 [5.2, 16.7] | 6.2 | 88.5 |
| Kimodo re-synth: path+hands | 39.6 [29.2, 49.0] | 6.2 | 77.1 |
| subtle: all cues | 99.0 [96.9, 100.0] | 6.2 | 90.6 |
| subtle: style only | not run yet | | |
| subtle: habit only | not run yet | | |
| subtle + camera realism | 97.9 [94.8, 100.0] | 6.2 | 83.3 |
| subtle + realism + zoom +-25% | 97.9 [94.8, 100.0] | 6.2 | 86.5 |
| ... + stature spread x0.6 | 97.9 [94.8, 100.0] | 6.2 | 83.3 |
| ... + camera height/tilt | 100.0 [100.0, 100.0] | 6.2 | 80.2 |
| v2 (24 people, calibrated): all cues | not run yet | | |
| v2 (24 people, calibrated): body only | not run yet | | |
| v2 (24 people, calibrated): style only | not run yet | | |
| v2 (24 people, calibrated): habit only | not run yet | | |
| v2 (24 people, calibrated): look only | not run yet | | |
| v2 (24 people, calibrated): control | not run yet | | |
| open set: 40 prompts, 24 people (video) | 97.5 [96.4, 98.5] | 3.9 | 61.1 |
| *real KTH (ilic)* | 92.5 [90.3, 94.5] | 4.0 | 92.0 |

## B. Screen privacy by disguise and identity channel (privacy 0-100, higher = more hidden)

privacy = 100 x (1 - leakage) relative to raw footage of the same variant; '·' = channel not identifiable on raw footage there, so leakage is undefined. Utility = action retained (full variant).

| disguise | all cues | body only | style only | habit only | look only | no cue (control) | Kimodo re-synth: path | Kimodo re-synth: path+hands | subtle: all cues | subtle: style only | subtle: habit only | subtle + camera realism | subtle + realism + zoom +-25% | ... + stature spread x0.6 | ... + camera height/tilt | v2 (24 people, calibrated): all cues | v2 (24 people, calibrated): body only | v2 (24 people, calibrated): style only | v2 (24 people, calibrated): habit only | v2 (24 people, calibrated): look only | v2 (24 people, calibrated): control | open set: 40 prompts, 24 people (video) | utility (full) | *KTH privacy* | *KTH utility* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | – | – | – |
| black | 100 | 100 | 100 | 100 | 100 | · | 100 | 100 | 100 | · | · | 100 | 100 | 100 | 100 | · | · | · | · | · | · | 100 | 0 | 100 | 0 |
| gray | 9 | 0 | 48 | 67 | 15 | · | 0 | 16 | 4 | · | · | 10 | 12 | 15 | 18 | · | · | · | · | · | · | 19 | 97 | 0 | 100 |
| blur4 | 2 | 52 | 35 | 100 | 7 | · | 0 | 44 | 2 | · | · | 8 | 14 | 11 | 19 | · | · | · | · | · | · | 8 | 91 | 8 | 91 |
| blur8 | 0 | 52 | 70 | 92 | 6 | · | 0 | 41 | 1 | · | · | 12 | 14 | 11 | 16 | · | · | · | · | · | · | 15 | 88 | 13 | 72 |
| blur16 | 6 | 41 | 74 | 92 | 12 | · | 25 | 84 | 6 | · | · | 20 | 32 | 32 | 33 | · | · | · | · | · | · | 32 | 63 | 15 | 57 |
| down4 | 0 | 41 | 52 | 75 | 1 | · | 0 | 50 | 3 | · | · | 6 | 10 | 9 | 8 | · | · | · | · | · | · | 7 | 97 | 6 | 95 |
| down8 | 0 | 44 | 30 | 75 | 3 | · | 25 | 78 | 2 | · | · | 11 | 12 | 16 | 17 | · | · | · | · | · | · | 13 | 82 | 14 | 90 |
| down16 | 2 | 22 | 65 | 92 | 11 | · | 0 | 53 | 4 | · | · | 10 | 17 | 22 | 31 | · | · | · | · | · | · | 21 | 83 | 20 | 76 |
| down32 | 13 | 59 | 83 | 58 | 16 | · | 75 | 69 | 16 | · | · | 27 | 32 | 31 | 30 | · | · | · | · | · | · | 38 | 57 | 29 | 53 |
| down64 | 84 | 81 | 91 | 75 | 86 | · | 0 | 97 | 84 | · | · | 90 | 93 | 97 | 92 | · | · | · | · | · | · | 92 | 34 | 77 | 22 |
| personbox_black | 79 | 41 | 91 | 100 | 98 | · | 0 | 81 | 90 | · | · | 83 | 92 | 92 | 93 | · | · | · | · | · | · | 94 | 57 | 14 | 89 |
| personbox_blur16 | 26 | 70 | 74 | 92 | 30 | · | 50 | 66 | 29 | · | · | 56 | 68 | 60 | 66 | · | · | · | · | · | · | 60 | 60 | 13 | 86 |
| motion_down8 | 37 | 33 | 13 | 58 | 47 | · | 50 | 38 | 33 | · | · | 66 | 69 | 74 | 70 | · | · | · | · | · | · | 81 | 95 | 53 | 94 |
| motion_down16 | 28 | 30 | 35 | 67 | 47 | · | 0 | 50 | 30 | · | · | 64 | 74 | 81 | 78 | · | · | · | · | · | · | 87 | 89 | 67 | 91 |
| motion_down32 | 49 | 59 | 52 | 33 | 61 | · | 0 | 47 | 36 | · | · | 70 | 76 | 81 | 76 | · | · | · | · | · | · | 87 | 91 | 76 | 86 |
| motion_down64 | 79 | 100 | 74 | 67 | 85 | · | 0 | 88 | 79 | · | · | 97 | 97 | 94 | 97 | · | · | · | · | · | · | 98 | 40 | 94 | 53 |
| pose | 63 | 44 | 48 | 92 | 99 | · | 25 | 53 | 79 | · | · | 83 | 89 | 86 | 82 | · | · | · | · | · | · | 93 | 85 | 79 | 98 |
| pose_canon | 82 | 70 | 57 | 83 | 99 | · | 100 | 72 | 89 | · | · | 84 | 85 | 84 | 88 | · | · | · | · | · | · | 92 | 72 | 89 | 86 |
| pose_canon_down4 | 79 | 48 | 57 | 92 | 99 | · | 100 | 84 | 89 | · | · | 88 | 93 | 90 | 94 | · | · | · | · | · | · | 91 | 80 | 93 | 81 |
| pose_canon_down8 | 74 | 41 | 87 | 92 | 100 | · | 75 | 62 | 78 | · | · | 75 | 83 | 84 | 88 | · | · | · | · | · | · | 93 | 65 | 94 | 79 |
| pose_canon_down16 | 75 | 37 | 48 | 100 | 100 | · | 0 | 66 | 79 | · | · | 86 | 83 | 90 | 83 | · | · | · | · | · | · | 93 | 55 | 96 | 66 |
| pose_canon_down32 | 82 | 52 | 43 | 92 | 98 | · | 75 | 78 | 87 | · | · | 83 | 86 | 91 | 87 | · | · | · | · | · | · | 92 | 46 | 97 | 60 |
| pose_canon_fixed | 91 | · | 70 | 50 | · | · | 25 | 75 | 93 | · | · | 93 | 95 | 92 | 98 | · | · | · | · | · | · | 97 | 77 | 87 | 82 |
| pose_canon_fixedy | 91 | · | 70 | 83 | · | · | 0 | 78 | 91 | · | · | 94 | 95 | 94 | 96 | · | · | · | · | · | · | 96 | 77 | 92 | 86 |

## C. Tiny3D attacker, identity top-1 % (one family, one seed: optimistic privacy)

| disguise | all cues | body only | style only | habit only | look only | no cue (control) | Kimodo re-synth: path | Kimodo re-synth: path+hands | subtle: all cues | subtle: style only | subtle: habit only | subtle + camera realism | subtle + realism + zoom +-25% | ... + stature spread x0.6 | ... + camera height/tilt | v2 (24 people, calibrated): all cues | v2 (24 people, calibrated): body only | v2 (24 people, calibrated): style only | v2 (24 people, calibrated): habit only | v2 (24 people, calibrated): look only | v2 (24 people, calibrated): control | open set: 40 prompts, 24 people (video) | action % (full) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw | 100 | 38 | 10 | 5 | 94 | 5 | 6 | 28 | 99 | 4 | 6 | 98 | – | – | – | – | – | – | – | – | – | 98 | 77 |
| blur8 | 100 | 7 | 5 | 4 | 93 | 7 | – | – | 97 | 5 | 7 | – | – | – | – | – | – | – | – | – | – | 96 | 39 |
| pixel8 | 99 | 36 | 7 | 6 | 94 | 7 | – | – | 99 | 5 | 6 | – | – | – | – | – | – | – | – | – | – | 97 | 73 |
| motion8 | 70 | 47 | 39 | 14 | 26 | 8 | – | – | 76 | 21 | 10 | 79 | – | – | – | – | – | – | – | – | – | 39 | 85 |
| silhouette | 83 | 69 | 29 | 15 | 6 | 3 | 8 | 51 | 70 | 24 | 16 | 75 | – | – | – | – | – | – | – | – | – | 49 | 89 |
| stick | 72 | 55 | 42 | 12 | 5 | 7 | 7 | 48 | 56 | 25 | 4 | – | – | – | – | – | – | – | – | – | – | 22 | 85 |
| stick_canon_hips | 65 | 39 | 42 | 17 | 5 | 7 | – | – | 51 | 24 | 4 | 46 | – | – | – | – | – | – | – | – | – | 20 | 84 |
| stick_canon | 40 | 5 | 42 | 12 | 5 | 7 | 7 | 48 | 19 | 25 | 4 | 26 | – | – | – | – | – | – | – | – | – | 6 | 89 |

Chance: identity 6.25 %, action 16.7 %.

