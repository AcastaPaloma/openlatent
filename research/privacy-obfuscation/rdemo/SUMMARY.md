# Robust demo: what was measured (2026-11-24)

Goal (`GOAL.md`): someone uploads a video; it is disguised in real time, whatever the camera angle and room; no
attacker can tell who is in it, and the action stays recognisable. Full log with every number: `JOURNAL.md`.

## The method

1. **Perceive** (`perceive.py`): every person's 2D keypoints (rtmlib) -> 3D pose (VideoPose3D) -> metric depth and
   gravity (DepthPro2 floor plane, checked against the body axis). 99.6% of people found from any camera angle,
   1.3 s per 4 s clip.
2. **View-free stick** (`skel.py`): bones set to one template, stride rescaled, feet on the floor, one fixed virtual
   camera, no pixel of the room.
3. **Release = Kimodo re-performance** (`resynth.py`): keep only each person's ground path and the recognised
   action; Kimodo performs that action again along that path on a neutral body; draw it with step 2.

Step 2 alone fixes angle and room. It does not fix identity: how someone moves names them. Step 3 removes that.

## Results

Identity = top-1 of the strongest attacker retrained on the release (higher is worse). "3D-joint attacker" reads the
3D joints directly, which also covers anyone lifting a stick video back to 3D.

### Synthetic people (16, any camera angle, random rooms; chance 6.2)
| release | action | identity, video attackers | identity, 3D-joint attacker |
|---|---:|---:|---:|
| raw video | 84.9 | 99.8 | 99.0 |
| view-free stick of the real motion | 91.1 | 58.9 | 86.6 |
| learned BDQ (x32 pool) | 58.0 | 12.0 | - |
| **re-performance (recognised action)** | **88.0** | **14.6** | **11.8** |

- Angle: trained on KTH-like cameras, tested from ceiling corners and behind, raw video falls 84.9 -> 70.1, a 2D stick
  falls to 38.7, the view-free stick keeps 90.6.
- Room: when each person films in their own room, raw video and blur identify 100%, BDQ 83.7; the stick and the
  re-performance are unchanged (no room pixels). Confirmed on real homes (Charades): BDQ 58.7 vs stick 10.7.
- Multi-person (2-3 per scene, who is present, mAP, chance 15.6): raw 97.8, view-free stick 73.8, re-performance 22.2
  at action mAP 91.7 (raw 77.9).

### Real people, KTH (25, joints perceived from video; chance 4.0)
| release | action | identity, worst video/skeleton attacker | identity, 3D-joint attacker |
|---|---:|---:|---:|
| raw video | 94.4 | 99.3 | 47.2 (perceived joints) |
| 2D stick | 95.7 | 45.3 | - |
| view-free stick of the real motion | 90.3 | 32.8 | 45.4 |
| **re-performance (KTH-trained recogniser)** | **82.9** | **5.6** | **3.2** |

### Real people at home, Charades (134, 157 object actions; chance 0.7)
| release | action mAP (chance ~2.8) | identity, video attackers | identity, 3D-joint attacker |
|---|---:|---:|---:|
| raw video | 10.8 | 90.0 | 20.5 |
| view-free stick of the real motion | 5.2 (U 34) | 10.7 (P 89) | 14.1 |
| 2D stick | 6.1 (U 44) | 25.7 (P 72) | - |
| learned BDQ x32 | 4.3 (U 23) | 58.7 (P 35) | - |

## What the demo can claim

- On real footage of known people (KTH), every attacker we tried is at chance on the release (5.6 / 3.2 vs 4.0), and
  85% of the action signal is kept. It runs at 1.45x real time for one person and 1.02x for three on one A100.
- The result does not depend on camera angle or room by construction, and the benchmarks confirm it.

## What it cannot claim

- **Not "anonymous"**: privacy is measured against the attackers tried (retrained frame, video, skeleton and 3D-joint
  networks). An attacker family we did not try could do better.
- **Actions outside the recogniser's vocabulary**: the demo recognises KTH's 6 actions reliably (92% on real KTH).
  Open-vocabulary recognition (TMR over 203 prompts) works on clean motion (80% / top-5 80%) but not yet on perceived
  motion (~30% on KTH's 6): perception noise; experimental switch RDEMO_OPEN=1.
- **Object-centric activity** (Charades): a skeleton keeps ~30% of the action signal; no skeleton release, including
  re-performance, shows the cup or the door.
- **Coverage gaps**: KTH running clips where the runner crosses the frame are left out (210 of 2,391); gravity from
  high synthetic cameras is poor (the release is robust to it, the comparison panel is not); one synthetic roster.
- **Licences**: DepthPro2 and VideoPose3D are research-only, so a commercial demo needs other perception models.
  Kimodo's weights allow commercial use.

## Open

Open-vocabulary on perceived motion (motion refiner or stronger 3D pose), Charades re-performance (needs prompts for object actions), KTH windows centred on the person, other
attacker families (gait recognition networks), and a held-out-person test in the demo (two uploads of the same
person).
