#!/usr/bin/env bash
# CASIA-B gait: application to CBSR. Prints the steps; downloads nothing, submits nothing.
set -eu
cat <<'TXT'
CASIA Gait Database, Dataset B  (CBSR, Institute of Automation, Chinese Academy of Sciences, ICPR 2006)
  page     http://www.cbsr.ia.ac.cn/english/Gait%20Databases.asp  (did not load when this suite was written)
  access   NOT VERIFIED. Historically: free for research, by application/agreement to CBSR. Confirm the current
           procedure and terms on the CBSR page before use, and check that identity recognition is a permitted use.
  size     124 subjects x (6 normal + 2 bag + 2 coat walks) x 11 views (0-180 deg) = 13,640 indoor RGB videos, 320x240.
  names    001-nm-01-090.avi  (subject, condition nm/bg/cl, sequence, view angle)

From research/privacy-obfuscation on the GPU host (no table needed):

  mkdir -p suites/public/data && ln -s /path/to/casia_b_videos suites/public/data/casia_b
  python -m privharness ingest suites/public/casia_b.json ~/work/harness/casia_b
  python -m privharness search ~/work/harness/casia_b --parallel 2
TXT
