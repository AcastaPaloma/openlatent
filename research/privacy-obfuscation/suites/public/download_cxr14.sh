#!/usr/bin/env bash
# NIH ChestX-ray14: open download, attribution required. Prints the steps; downloads nothing (about 42 GB).
set -eu
cat <<'TXT'
NIH ChestX-ray14  (NIH Clinical Center, CVPR 2017)
  page     https://nihcc.app.box.com/v/ChestXray-NIHCC  (12 images_*.tar.gz parts, Data_Entry_2017_v2020.csv,
           train_val_list.txt, test_list.txt, README; NIH also ships batch_download_zips.py)
  licence  "There are no restrictions on the use of the NIH chest x-ray images." Attribution: link the NIH download
           site, cite Wang et al. CVPR 2017, acknowledge the NIH Clinical Center as data provider.
           This is the programme's sanctioned dataset for re-identification work (research/adversarial data-use gate).
  size     112,120 frontal radiographs, 30,805 patients, 1024x1024 8-bit PNG, about 42 GB of archives.

After downloading and extracting (all parts unpack into images/), from research/privacy-obfuscation:

  mkdir -p suites/public/data && ln -s /path/to/ChestXray-NIHCC suites/public/data/cxr14
  python suites/public/make_tables.py cxr14 suites/public/data/cxr14 suites/public/tables/cxr14.csv \
      --entries suites/public/data/cxr14/Data_Entry_2017_v2020.csv --test-list suites/public/data/cxr14/test_list.txt
  python -m privharness ingest suites/public/cxr14_demographics.json ~/work/harness/cxr14_demographics
  python -m privharness search ~/work/harness/cxr14_demographics --parallel 2

  python suites/public/make_tables.py cxr14 suites/public/data/cxr14 suites/public/tables/cxr14_patients.csv \
      --entries suites/public/data/cxr14/Data_Entry_2017_v2020.csv --test-list suites/public/data/cxr14/test_list.txt \
      --patients 200 --min-images 20
  python -m privharness ingest suites/public/cxr14_patients.json ~/work/harness/cxr14_patients
  python -m privharness search ~/work/harness/cxr14_patients --parallel 2
TXT
