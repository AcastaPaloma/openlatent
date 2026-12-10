# Your own videos

Film people doing actions (jumping, punching, waving...), and the harness finds the disguise that keeps the action recognisable while hiding what you choose to protect.

**The one rule that decides everything: the thing you hide must vary.** The harness measures privacy by training attackers to recognise the secret. If every clip shows the same person, there is one class, nothing to tell apart, and privacy cannot be measured. So either:

- **(a) Film several people** (friends doing the same actions). This tests identity hiding, the real question. Aim for **10 or more people**. Below 10, body shape and movement alone tell people apart: UTD-MHAD's 8 people were recognisable under every disguise tried (the best one hid about half), and the planner warns about this (rule R4).
- **(b) Film alone, varying something you control:** outfit, location, day or lighting. Use `--solo` and `description_solo.json`, where the first name slot is the outfit. Be clear about what this answers: *can a disguise hide what I'm wearing?* Your body and way of moving stay the same in every clip, so it says nothing about hiding *who* you are.

Film only people who have agreed to it, and keep the files private. The harness never redistributes data. Footage stays on the VM, and only scores and logs come back to the laptop.

## Naming

```
<person>_<action>_<scene>_<take>.mp4        p03_punch_garage_t2.mp4
<outfit>_<action>_<scene>_<take>.mp4        redhoodie_jump_park_t1.mp4      (--solo)
```

- Letters and digits only inside a slot. Underscores separate the four slots.
- Sub-folders are fine (`alice/p03_punch_garage_t2.mp4`).
- `.mp4 .mov .m4v .avi .mkv .webm` all work.
- A take is one continuous recording. Clips cut from it get `_c01`, `_c02`... (`check_videos.py --split-seconds` does this), and the harness keeps every clip of a take on the same side of the train/test split. Otherwise attackers would be tested on seconds of footage they trained on.

This is the same shape the UI's guided setup recognises when you click the slots of a file name.

## What to film

| | with friends (recommended) | alone |
|---|---|---|
| actions | 6, e.g. jump, punch, kick, wave, squat, clap | same 6 |
| what varies | 12 people | 10 outfits, over several days if you can |
| scenes | 2 (e.g. living room, garage), **every person in every scene** | 2 |
| takes | 3 per person × action × scene, ~12 s each, repeating the action | 3 |
| total | 432 takes → ~1,300 four-second clips | 360 takes → ~1,100 clips |
| filming time | ~7 min of footage per person | ~70 min in all |

**Why these sizes.** KTH, the dataset the harness does best on, has 25 people × 6 actions × 4 scenarios = 2,391 clips (598 in the test set). There, stick figures with identical bodies, pixelated ×16, hid identity 89/100 and kept the action 89/100. UTD-MHAD has 8 people and 861 clips, and the best disguise found hid only 52/100. Below about 600 clips the retrained attackers and the 95% intervals get unreliable. `check_videos.py` flags that, along with fewer than 4 takes per person.

**Balance.** Every person should do every action in every scene. If only Sam films in the garage, the garage gives Sam away, and the harness rightly counts that against privacy. The preflight lists gaps.

## Phone setup

- **Landscape**, on a tripod or propped steady. No zooming or panning during a take.
- Whole body in frame, head to feet with some margin, about 3–4 m away at hip height.
- 720p or 1080p at 30 fps is plenty. The harness shrinks everything to 112 px on the short side and 25 fps. Switch off beauty filters and HDR video if you can.
- Start each take at a slightly different moment and spot. Identical retakes in an identical place can be flagged as near-duplicates across the split.

## From phone to verdict

```bash
cd research/privacy-obfuscation/suites/own_videos

# 0. (optional) try the whole path with synthetic stick-figure clips first: no filming, a few seconds, <1 MB
#    (make_sample.py needs numpy; check_videos.py needs only Python 3)
python3 make_sample.py /tmp/own_sample && python3 check_videos.py /tmp/own_sample

# 1. copy the phone videos into one folder, named as above, then cut takes into 4 s clips and check them
python3 check_videos.py ~/Movies/takes --split-seconds 4 --out ~/Movies/clips --host ubuntu@<vm-address>
#    (add --solo if you filmed alone)
```

The preflight runs on the laptop, needs Python 3 and ffmpeg (`brew install ffmpeg`), and prints the exact commands that follow:

2. **Upload** the clips to the VM with the printed `rsync` line.
3. **Start** the run, either from the UI (`python -m privharness ui` → Test a dataset → *A description file* → paste the `description.vm.json` it wrote), or by hand with the printed `tmux` command. The hand-started run uses the same layout as the UI's, so the UI can still follow it.
4. **Read the verdict** in the UI, or `report.md` on the VM.

**Yes, the real run needs a GPU VM.** Ingest is CPU work, but profiling (DINOv2, R(2+1)D, Keypoint R-CNN), screening and above all evaluation (attackers retrained from scratch on every disguise) need a GPU. The saved logs show roughly 7 hours for UTD-MHAD's 861 clips and about 20 hours for KTH's 2,391 on one GPU. Any SSH-reachable GPU machine works (`scripts/setup_vm.sh` prepares it). A laptop can do steps 0–1 and read results, not the search itself.

## Files

| file | what |
|---|---|
| `description.json` | harness setup: keep the action, hide identity (first slot), recordings = takes, scenes as a group, stratified 75/25 split per person |
| `description_solo.json` | the same with the outfit as the secret |
| `check_videos.py` | laptop preflight: naming, counts, balance, decode check, take cutting, next commands |
| `make_sample.py` | synthetic stick-figure clips in the same naming, for a smoke test (scores on them mean nothing) |

`tests/test_own_videos.py` checks that both descriptions read this naming through the real `ingest`, and that the preflight refuses a single person.
