# Public deployment suite

**Purpose.** The harness has run on KTH, Charades, UTD-MHAD, VP-UCF101 and VP-HMDB51. All five are small or mid-sized, mostly RGB from a single camera, and four of the five are lab or web clips. This suite adds six public datasets. Each one tests a regime the first five do not:
- many identities;
- simultaneous views and changes of viewpoint;
- depth sensing;
- outdoor aerial footage;
- unscripted real homes;
- demographic secrets on unseen people;
- images with no people in them.

Each dataset states in advance what result would count as the method working or failing, using the harness's own scores.

Everything lives in `suites/public/`. Read [harness.md](harness.md) first for the pipeline and the scores.

## Shortlist (ranked)

| # | dataset | new regime tested | access (verified 2026-11-10) | size |
|---|---|---|---|---|
| 1 | **NTU RGB+D 60 / 120** | 40 / 106 identities; three simultaneous views; cross-setup; depth | gated: ROSE Lab account, request form, release agreement; approved by hand | 56,880 / 114,480 samples; RGB 136 + 124 GB, masked depth 83 + 64 GB |
| 2 | **UAV-Human** | outdoor, moving drone camera, small people, day/night; 119 identities whose clothes change between setups; gender and clothing secrets | click-through terms, then a public Google Drive folder | 67,428 multi-modal sequences, 155 actions; RGB-only size not stated |
| 3 | **NIH ChestX-ray14** | still images with no people, medical multilabel utility, sex and age on unseen patients, patient re-identification; links to the programme's CXR/CT work | open download; attribution only | 112,120 images, 30,805 patients, about 42 GB |
| 4 | **Toyota Smarthome (trimmed)** | real apartment, unscripted elderly, 7 cameras, faces already blurred, identity across sessions | request form with an institutional e-mail | 16,115 clips, 31 activities, 18 subjects; size not stated |
| 5 | **ETRI-Activity3D** | 100 identities in a home-like apartment at robot height; demographic secret (elderly vs young) on unseen people | signed EULA upload. **The licence ends 31 Dec 2026** and the data must then be discarded | 112,620 samples, 55 actions; RGB 296 GB |
| 6 | **CASIA-B** (reserve) | gait: task and secret both live on the walking body; 124 identities, 11 views | **not verified** (the CBSR site did not load) | 13,640 videos, 320×240 |

### Coverage against the five finished datasets

| regime | done (KTH, Charades, UTD, VP-UCF, VP-HMDB) | added here |
|---|---|---|
| ≥ 100 identities | Charades (90) | NTU 120 (106), UAV-Human (119), ETRI (100), CASIA-B (124), CXR14 patients (200) |
| simultaneous views / new viewpoint | none | NTU (3 cameras), ETRI (8), CASIA-B (11), Toyota (7) |
| new session or clothing at test time | KTH scenario split | NTU `cross_setup`, UAV-Human `cross_setup` (clothes change), Toyota `cross_session` |
| depth sensor | none | NTU masked depth |
| outdoor, moving camera | VP-UCF/HMDB (web) | UAV-Human (drone) |
| unscripted home | Charades (scripted at home) | Toyota Smarthome |
| demographic secret on people never seen in training | VP attributes (web, implied by task) | ETRI age group, CXR14 sex and age |
| images, no people | none | ChestX-ray14 |

## Validity gates: read a dataset's outcome only when these pass

These come from the report's own checks (`report.py`) and the ingest audit:

1. **ingest:**
   - decode failures are at most 1% of media;
   - `near_duplicates_across_split` is at most 2% of test items;
   - every class of every multiclass secret appears in both train and test.
2. **measurable:** every secret is measurable under `within` (raw is at least 2 points above the baseline).
3. **black control:** passes for every secret.
4. **robustness:** certified privacy is at least the recommendation's headline privacy minus 10.
5. **screening:** the screening-to-evaluation rank correlation is reported and is at least 0.5.

**Verdicts:**
- A gate failure voids the dataset's run. It is a harness or data bug, not evidence about obfuscators.
- **The suite passes** when:
  - every dataset clears the gates;
  - at least 5 of the 6 predicted outcomes below hold.
- Some datasets predict an honest negative. For those, "the method works" means the report says *no* candidate reaches the bar. It does not mean that one does.

## Datasets

All commands run from `research/privacy-obfuscation` on the GPU host. Each `download_<name>.sh` prints the access steps, the licence summary and the exact commands. It downloads, accepts and submits nothing.

**Data location:** data is linked into `suites/public/data/<name>`. Item tables are generated into `suites/public/tables/`. Both folders are git-ignored.

**Why some datasets need a table:**
- Where the unit that must stay on one side of the split is not a contiguous part of the file name, a table is built with `make_tables.py`. Examples:
  - NTU: the performance without the camera;
  - ETRI: the performance across eight cameras;
  - Toyota: one activity in one long video.
- Otherwise the description's folder regex reads the names directly. These are UAV-Human, CASIA-B and NTU cross-view.

### 1. NTU RGB+D 60 / 120

- **Labels:** the file name `SsssCcccPpppRrrrAaaa` gives setup, camera, performer, replication and action. Subject IDs survive in every file name.
- **Licence:** academic, non-commercial. No redistribution, and no derived datasets without ROSE Lab's permission.
- **Descriptions:**
  - `ntu60_rgb.json`:
    - action is the utility; performer identity is the secret.
    - Recording = performance: all three cameras of one performance stay on one side.
    - The split is stratified by identity, 25% test, so every performer is on both sides. This is closed-set identity, so NTU's own cross-subject split cannot be used for the identity secret.
    - The extra group `setup` adds `cross_setup`: identity on unseen days, backgrounds and camera heights.
    - Decoded at 10 fps and 112 px, about 100–115 GB (rough estimate).
  - `ntu120_rgb.json`: the same rules with 106 performers. The table is built with `--cameras 2` to bound storage.
  - `ntu60_rgb_crossview.json`:
    - NTU's cross-view benchmark: utility and attackers train on cameras 2–3 and are tested on camera 1. Folder regex, source = file.
    - Training contains other views of the same performance. So read it next to `ntu60_rgb`, as "identity under a new viewpoint", not as an independent headline.
  - `ntu60_depth.json`:
    - `prep_ntu_depth.py` first converts the 16-bit masked depth to 8-bit frame folders at 10 fps.
    - This step is needed because ingest's OpenCV reader drops the low byte of 16-bit PNGs. That squeezes a person at 1.5–4.5 m into grey levels 5–17.
- **Works:**
  - `ntu60_rgb`: the recommendation reaches PUS ≥ 75 with certified privacy ≥ 65, and `cross_setup` privacy ≥ 50. This is the KTH result (canonical stick figures plus a downsample) transferring to a 40-person lab.
  - `ntu120_rgb`: the same family is recommended, with PUS within 15 points of NTU 60.
  - Cross-view: privacy ≥ `ntu60_rgb`'s.
  - Depth: PUS ≥ 60.
- **Fails:**
  - `ntu60_rgb`: best PUS < 60.
  - Cross-view privacy far below `ntu60_rgb`'s. This would mean attackers match the performance across cameras.
- **Recorded, not counted as a failure:** a depth skeleton rate below 50%. R1 then skips stick figures, which is a limit of the RGB-trained keypoint detector.

### 2. UAV-Human

- **Labels:** everything is in the file name, e.g. `P070S01G10B00H10UC102000LC092000A031R0_09131758.avi`:
  - P is the person and S the setup (it changes with clothes, hat or backpack);
  - G is gender (1 male, 2 female, 0 n/a; the n/a items are dropped);
  - B is backpack and H is hat;
  - UC/LC are upper and lower clothing;
  - A is the action and R the replicate.
- **Licence:** non-commercial research only. No sharing. "Must not be altered to produce a new dataset without written consent": decoded frames stay on the host and are never released. Subjects consented to release, including for re-identification.
- **Description:** `uav_human.json`:
  - utility: action (155 classes);
  - secrets: identity, gender and upper-clothing colour;
  - split stratified by identity; `cross_setup` = identity across a change of clothes.
  - The UC/LC fields are read as a 2-digit colour plus a 1-digit style for the main subject. The README's colour codes 0–11 and style codes 0–3 imply this, but it is not stated outright: check on real names.
- **Works:**
  - identity privacy ≥ 60 within and ≥ 50 under `cross_setup`, at utility ≥ 50;
  - gender privacy ≥ 50;
  - upper-colour privacy near 100 for colour-free candidates (gray, motion maps, stick figures).
- **Fails:**
  - high identity privacy within but < 30 under `cross_setup`: it hides clothes, not people;
  - or skeletons are found on fewer than 50% of frames (small people seen from above), so R1 removes the person-centric families, and nothing else reaches privacy 50.

### 3. NIH ChestX-ray14

- **Labels:** `Data_Entry_2017_v2020.csv`:
  - findings, "|"-separated (14 classes; "No Finding" is all zeros);
  - patient ID, age, sex, view (PA/AP).
- **Splits:**
  - The official `test_list.txt` is patient-disjoint; `make_tables.py` asserts this.
  - Ages over 100 are entry errors and are left unlabelled.
- **Licence:** no restrictions; attribution only. It is also the programme's sanctioned dataset for re-identification (research/adversarial data-use gate).
- **Descriptions:**
  - `cxr14_demographics.json`:
    - secrets: sex and age band (00–29, 30–44, 45–59, 60–74, 75–100);
    - split: official, patient-disjoint; recording = patient;
    - `cross_view` holds out PA or AP;
    - decoded at 224 px.
  - `cxr14_patients.json`:
    - closed-set re-identification among the 200 most-imaged patients (each with at least 20 images);
    - each radiograph is its own recording.
    - These patients are sicker than average (ICU, AP views).
- **Works:**
  - `plan.json` records R1 skipping every person, skeleton, temporal and learned family;
  - the black control passes on images;
  - the report gives the expected negative: no candidate reaches sex privacy ≥ 50 at utility ≥ 50.
- **Fails:**
  - a blur or downsample is reported with sex privacy ≥ 60 at utility ≥ 60. That would contradict research/adversarial T2/T3, where no image floor got near useful leakage at raw utility. Treat it as a failure until a stronger attacker re-run confirms it.
- **Known gap:** the harness has no learned obfuscator for images (harness.md, *Known limits*), so this dataset measures the fixed families and the planner's feasibility rules.

### 4. Toyota Smarthome (trimmed)

- **Labels:** the file name, e.g. `Cook.Cleandishes_p02_r00_v02_c03.mp4`:
  - activity, subject `p`, camera `c`, as public loaders read them (`YangDi666/UNIK`);
  - `r` and `v` are undocumented. They are taken to be the clip index and the long source video.
- **Licence:** academic only. The full PDF behind the request form was not reviewed. Faces are blurred in the release.
- **Description:** `toyota_smarthome.json`:
  - recording = one activity's clips within one camera's long video (`p_v_c_activity`);
  - `cross_camera` holds out cameras;
  - `cross_session` holds out whole sessions `p_v`: identity on a day never seen.
  - Decoded at 6.25 fps, like Charades.
- **Why not use the whole long video as the recording:** it holds many activities, so `cross_utility` would have **no test items**. See *Harness issues* below.
- **Works:**
  - identity PUS ≥ 60 with certified privacy ≥ 50;
  - `cross_session` privacy ≥ 40.
- **Fails:** raw identity is near 100% despite the blurred faces, and nothing reaches privacy 40 at utility 50.

### 5. ETRI-Activity3D

- **Labels:** the file name `A001_P001_G001_C001.mp4` gives action, person, group/place and camera.
  - Persons P001–P050 are elderly (64–88 years) and P051–P100 are young adults. This is inferred from the paper's cross-age test IDs.
  - Cameras: four platforms at 70 and 120 cm. The default table keeps cameras 2 and 6 (taken to be 120 cm), about 125 GB decoded.
- **Licence:** a signed EULA. Research only. No third parties. Blur faces in any figure. **Valid until 31 Dec 2026, then discard**, so plan the run and the deletion of decoded frames before that date.
- **Descriptions:**
  - `etri_identity.json`:
    - 100 identities, stratified;
    - recording = performance (all cameras kept);
    - `cross_place` holds out G values.
  - `etri_age.json`:
    - secret: elderly vs young;
    - split: the paper's cross-subject split (test persons 3, 6, …, 99), so the attacker meets only unseen people and cannot shortcut through identity.
- **Works:**
  - identity: PUS ≥ 70;
  - age: the profile places age in posture or motion (the elderly move more slowly). Then either a candidate reaches privacy ≥ 50 at utility ≥ 50, or the report states that none does.
- **Fails:** age privacy looks high only because raw age is not measurable.
- **Expected wording issue:** the planner's R4 warning ("identity among few people…") will fire on this 2-class demographic secret. Read it as a misfire.

### 6. CASIA-B (reserve)

- **Labels:** the file name `001-nm-01-090.avi` gives subject, condition (nm/bg/cl), sequence and view.
- **Access:** not verified. Confirm the terms with CBSR, including that identity recognition is a permitted use, before running.
- **Description:** `casia_b.json`:
  - utilities: condition (primary) and view; secret: identity;
  - recording = walk (`subject-condition-seq`, all 11 views), captured as one nested regex group;
  - `cross_utility` holds out one condition, i.e. identity across a change of coat or bag.
- **Works:** the frontier is honest. Hypervolume is low, and no candidate claims privacy ≥ 60 at utility ≥ 60 unless a robustness re-run confirms it.
- **Fails:** a high-PUS recommendation whose gait/skeleton attacker was skipped.

## Running the suite

```bash
cd research/privacy-obfuscation
bash suites/public/download_<name>.sh              # steps, licence, the exact commands for that dataset
python suites/public/make_tables.py ...            # only for table-based descriptions
python -m privharness ingest suites/public/<description>.json ~/work/harness/<name>
python -m privharness search ~/work/harness/<name> --parallel 2
```

`suites/public/suite.json` lists, in a machine-readable form:
- every run (description, prep, root);
- the gates;
- the works / fails criteria above.

A later runner or the web UI can read it.

## Validation (no data needed)

```bash
uv run --project ../.. python suites/public/validate_suite.py
```

**What the script does:**
- It writes empty files named exactly like each release into a temporary directory:
  - several setups, cameras and performers;
  - both age groups;
  - multi-image patients.
- It builds the tables with `make_tables.py`.
- It then runs the real harness code: `ingest.read_rows`, `build_targets`, `make_split`, `Spec.validate` and `protocols.build` for every protocol the planner would schedule.
- It also checks the regexes against names quoted by the dataset owners or public loaders:
  - UAV-Human's README example;
  - NTU's `S001C002P003R002A013`;
  - `Cook.Cleandishes_p02_r00_v02_c03.mp4`;
  - `A001_P001_G001_C001.mp4`;
  - `001-nm-01-090.avi`.

**Not exercised:** decoding.

**Result on 2026-11-10:** all 11 descriptions and all 5 documented-name checks pass. Every scheduled protocol has a non-empty test set. Every secret class is on both sides of the split, with one exception: CXR14 `age_band` has 4 of 5 classes in train. That comes from the 40-patient synthetic sample, not the real data.

## Harness issues found while building the suite

1. **Empty protocol test sets are not caught.**
   - **Cause:** `protocols.build` checks `min_test` *before* it removes test items that share a recording with training.
   - **When it bites:** a dataset whose recordings span several task classes. Toyota with whole long videos as recordings gave `cross_utility` 648 train / 0 test.
   - **Consequence:** evaluation then trains attackers and scores zero items. The suite avoids this (Toyota's recording is per activity).
   - **Suggested fix:** re-check `min_test` after the removal in `protocols.build`. `privharness/` is outside this suite's scope.
   - The same trap applies to a `cross_camera` group whenever the recording spans cameras. That is why NTU's and ETRI's performance-level descriptions do not declare a camera group.
2. **16-bit depth frames.** `ingest.decode_one` reads frame folders with `cv2.IMREAD_COLOR`, which drops the low byte of 16-bit PNGs. `prep_ntu_depth.py` works around it.
   - This rests on OpenCV's documented behaviour. It was not run here, because OpenCV is not installed in the laptop environment.
3. **R4 wording.** R4 fires for any multiclass secret with fewer than 10 classes and talks about identities. On ETRI's age group and CXR14's sex it misdescribes the secret.

## Not verified

- **CASIA-B:** access and licence (the CBSR site was unreachable).
- **Toyota Smarthome:** the full licence PDF, the meaning of `r` and `v`, and the archive size.
- **UAV-Human:** the RGB-only count and size, and the UC/LC digit layout.
- **ETRI-Activity3D:** the RGB file names. `A001_P001_G001_C001` is confirmed for the skeleton CSVs in public code and assumed for the MP4s. Also the camera-to-height mapping.
- **NTU:** the IR suffix `_ir.avi`, which no description uses.
- **Storage:** decoded-storage figures are rough estimates.
- **No real data has been ingested.** The first real ingest of each dataset is the remaining check. `make_tables.py` prints how many names matched or were skipped, so a convention that differs from the one assumed fails loudly.

## Considered and not shortlisted

- **PKU-MMD:** no per-video subject ID in the published file names or label files (`0001-L.avi`, `0001-L.label`). An identity secret would need a mapping that is not public.
- **PA-HMDB51:** same videos and attribute style as VP-HMDB51, already done.
- **MSR Daily Activity 3D:** 10 subjects, 320 samples (ETRI paper, table I). Too small, and it trips R4.
- **NW-UCLA, IXMAS, Weizmann:** about 9–12 subjects each. Also too small, and they add no regime NTU and CASIA-B do not. Their access was not checked.
- **Kinetics / AVA subsets:** no person identity across videos. Attribute labels would have to come from another annotation (that is what VP-UCF/HMDB already are).
- **OU-ISIR gait:** silhouettes only, under a signed agreement. CASIA-B covers gait with RGB.

## Sources

- [NTU RGB+D](https://rose1.ntu.edu.sg/dataset/actionRecognition/) and [its FAQ](https://github.com/shahroudy/NTURGB-D)
- [UAV-Human](https://github.com/sutdcv/UAV-Human) and [download terms](https://sutdcv.github.io/uav-human-web/)
- [ChestX-ray14 (NIH Box)](https://nihcc.app.box.com/v/ChestXray-NIHCC) and [terms as restated by Google Cloud](https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest)
- [Toyota Smarthome](https://project.inria.fr/toyotasmarthome/) and [a public loader with the subject/camera parsing and splits](https://github.com/YangDi666/UNIK)
- [ETRI-Activity3D paper](https://arxiv.org/abs/2003.01920) and [EULA](https://ai4robot.github.io/resources/EULA_ETRIActivity3D_en.pdf)
- [PKU-MMD](https://struct002.github.io/PKUMMD)
