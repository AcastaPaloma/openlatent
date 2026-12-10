#!/usr/bin/env bash
# Toyota Smarthome (trimmed): request form. Prints the steps; downloads nothing, submits nothing.
set -eu
cat <<'TXT'
Toyota Smarthome Trimmed  (Toyota Motor Europe / Inria, ICCV 2019)
  page     https://project.inria.fr/toyotasmarthome/
  access   request form: name, WORK e-mail (personal addresses such as Gmail are ignored; if your institution uses
           Gmail, add a supervisor's name and e-mail), affiliation, version (Trimmed), a short project description,
           and agreement to the licence. Reply within ~3 days, otherwise toyotasmarthome@inria.fr.
  licence  academic research only (full licence PDF linked from the request page; read it before use, it was not
           reviewed here). Faces are blurred in the release.
  size     16,115 RGB+D clips, 31 activities, 18 seniors (60-80), 7 Kinect v1 cameras, 640x480. Archive size not stated.
  names    Cook.Cleandishes_p02_r00_v02_c03.mp4   (activity, subject p, r, v, camera c; as read by public loaders)

From research/privacy-obfuscation on the GPU host:

  mkdir -p suites/public/data && ln -s /path/to/smarthome_mp4 suites/public/data/toyota_smarthome
  python suites/public/make_tables.py toyota suites/public/data/toyota_smarthome suites/public/tables/toyota_smarthome.csv
  python -m privharness ingest suites/public/toyota_smarthome.json ~/work/harness/toyota_smarthome
  python -m privharness search ~/work/harness/toyota_smarthome --parallel 2
TXT
