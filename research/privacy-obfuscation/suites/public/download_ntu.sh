#!/usr/bin/env bash
# NTU RGB+D 60 / 120: gated. Prints the steps; downloads nothing, accepts nothing, holds no credentials.
set -eu
cat <<'TXT'
NTU RGB+D 60 / 120  (ROSE Lab, Nanyang Technological University)
  page     https://rose1.ntu.edu.sg/dataset/actionRecognition/   FAQ/code: https://github.com/shahroudy/NTURGB-D
  access   register an account, submit the request form, accept the Release Agreement; ROSE Lab approves by hand.
           One login covers both NTU RGB+D and NTU RGB+D 120. (If the form errors, the FAQ says to e-mail the lab.)
  licence  academic research only, non-commercial; no redistribution and no derived/new datasets without ROSE Lab's
           permission; images of subjects only in academic publications and presentations; cite CVPR 2016 + TPAMI 2019.
           The harness keeps decoded frames on the machine that holds the source and never publishes them.
  sizes    (official) RGB 1920x1080: 136 GB (60) + 124 GB (120 extra); masked depth: 83 + 64 GB;
           IR 512x424: 221 + 168 GB; skeletons 5.8 + 4.5 GB.
  names    nturgb+d_rgb/SsssCcccPpppRrrrAaaa_rgb.avi   (setup, camera, performer, replication, action)
           nturgb+d_depth_masked/SsssCcccPpppRrrrAaaa/MDepth-00000001.png  (16-bit, mm)
           NTU 60 = setups S001-S017, actions A001-A060, 40 performers; NTU 120 = S001-S032, A001-A120, 106 performers.

After approval, from research/privacy-obfuscation on the GPU host:

  mkdir -p suites/public/data
  ln -s /path/to/nturgb+d_rgb           suites/public/data/ntu_rgb       # folder holding the *_rgb.avi files

  # NTU 60, every camera (approx. 115 GB of decoded frames at 10 fps, 112 px)
  python suites/public/make_tables.py ntu suites/public/data/ntu_rgb suites/public/tables/ntu60_rgb.csv --max-action 60 --setups 1-17
  python -m privharness ingest suites/public/ntu60_rgb.json ~/work/harness/ntu60_rgb
  python -m privharness search ~/work/harness/ntu60_rgb --parallel 2

  # NTU 120, camera 2 only (one third of the samples, approx. 75 GB decoded)
  python suites/public/make_tables.py ntu suites/public/data/ntu_rgb suites/public/tables/ntu120_rgb.csv --cameras 2
  python -m privharness ingest suites/public/ntu120_rgb.json ~/work/harness/ntu120_rgb
  python -m privharness search ~/work/harness/ntu120_rgb --parallel 2

  # NTU 60 cross-view (no table: the description reads the file names directly; train cameras 2-3, test camera 1)
  python -m privharness ingest suites/public/ntu60_rgb_crossview.json ~/work/harness/ntu60_rgb_crossview
  python -m privharness search ~/work/harness/ntu60_rgb_crossview --parallel 2

  # NTU 60 depth: convert 16-bit masked depth to 8-bit frame folders first (10 fps)
  python suites/public/prep_ntu_depth.py /path/to/nturgb+d_depth_masked ~/work/data/ntu_depth8 --every 3 --setups 1-17
  ln -s ~/work/data/ntu_depth8 suites/public/data/ntu_depth8
  python suites/public/make_tables.py ntu suites/public/data/ntu_depth8 suites/public/tables/ntu60_depth.csv --kind depth --max-action 60
  python -m privharness ingest suites/public/ntu60_depth.json ~/work/harness/ntu60_depth
  python -m privharness search ~/work/harness/ntu60_depth --parallel 2
TXT
