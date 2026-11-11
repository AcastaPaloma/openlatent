#!/usr/bin/env bash
# UAV-Human: click-through terms, then a public Google Drive folder. Prints the steps; downloads nothing.
set -eu
cat <<'TXT'
UAV-Human  (SUTD, CVPR 2021)
  page     https://sutdcv.github.io/uav-human-web/   repo: https://github.com/sutdcv/UAV-Human
  access   the page shows Terms & Conditions; "By downloading the dataset, you agree to the terms" and links a Google
           Drive folder. Read and accept them yourself; this script does not.
  licence  non-commercial scientific research only; videos/images shown only in academic publications or
           presentations; no sharing or redistribution in part or full; must not be altered to produce a new
           dataset without the authors' written consent. Subjects signed consent forms for release (incl. re-ID).
  size     67,428 multi-modal sequences, 119 subjects, 155 actions, day and night, several urban and rural sites,
           flying UAV. Per-modality counts and the archive size are not stated on the pages read; download only the
           RGB videos.
  names    P070S01G10B00H10UC102000LC092000A031R0_09131758.avi
           P person, S setup (changes with clothes/hat/backpack), G gender (main, auxiliary; 1 male, 2 female, 0 n/a),
           B backpack, H hat, UC/LC upper/lower clothing (colour + style per person), A action, R replicate, _MMDDHHMM.

From research/privacy-obfuscation on the GPU host (no table needed; the description reads the names):

  mkdir -p suites/public/data && ln -s /path/to/uav_human_rgb suites/public/data/uav_human
  python -m privharness ingest suites/public/uav_human.json ~/work/harness/uav_human
  python -m privharness search ~/work/harness/uav_human --parallel 2
TXT
