#!/usr/bin/env bash
# ETRI-Activity3D: signed EULA. Prints the steps; downloads nothing, signs nothing.
set -eu
cat <<'TXT'
ETRI-Activity3D  (ETRI Human Robot Interaction Research Lab, IROS 2020)
  page     https://ai4robot.github.io/etri-activity3d-en   EULA: https://ai4robot.github.io/resources/EULA_ETRIActivity3D_en.pdf
  access   join as a member of the data-sharing platform, print, sign and upload the EULA; access follows.
  licence  research only, non-commercial; no transfer to any third party; tell ETRI before releasing a modified
           version; blur faces in any figure. THE LICENCE ENDS ON 31 DECEMBER 2026 (IRB approval) AND THE DATA MUST
           THEN BE DISCARDED: plan the run, and the deletion of decoded frames, before that date.
  size     112,620 samples, 55 actions, 100 subjects (P001-P050 elderly 64-88 y, P051-P100 young 20s), 8 Kinect v2
           cameras (4 platforms x 70/120 cm). RGB 1920x1080 MP4 = 296 GB (whole release about 4.4 TB with depth).
  names    A001_P001_G001_C001.mp4  (action, person, group/place, camera)

From research/privacy-obfuscation on the GPU host (two cameras keep decoded frames near 125 GB at 6.25 fps):

  mkdir -p suites/public/data && ln -s /path/to/etri_rgb suites/public/data/etri_activity3d
  python suites/public/make_tables.py etri suites/public/data/etri_activity3d suites/public/tables/etri.csv --cameras 2,6
  python -m privharness ingest suites/public/etri_identity.json ~/work/harness/etri_identity
  python -m privharness search ~/work/harness/etri_identity --parallel 2
  python -m privharness ingest suites/public/etri_age.json ~/work/harness/etri_age
  python -m privharness search ~/work/harness/etri_age --parallel 2
  # the two ingests decode the same videos twice; to save time, ingest once and copy frames/ into the second root
TXT
