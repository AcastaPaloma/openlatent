"""CCTV stress test for perception on UCF-Crime (Sultani, Chen, Shah, CVPR 2018; authors' release). ~/percep/venv311.

    python -m rdemo.ucf_stress <ucf_dir> <out.json> [--videos 300] [--windows 3] [--shard 0/1]

Samples videos across the 13 anomaly classes and normal footage, cuts up to `windows` evenly spaced 4 s windows per
video, runs rdemo.perceive and records ONLY aggregates per window: people tracked (seen in > 30% of frames), how much
of the window they were seen, the inferred camera tilt (angle between gravity and the image's up axis: 0 = level camera,
large = overhead CCTV), whether the floor plane and the body axis agreed, and timing. No frames, crops or joints are
kept: the footage shows real, identifiable people in real incidents.
There are no identity labels in UCF-Crime, so this measures perception robustness, not privacy.
"""

import argparse
import glob
import json
import os
import time

import numpy as np


def main():
    from . import perceive as Pc
    from .demo.pipeline import read_video
    ap = argparse.ArgumentParser()
    ap.add_argument("ucf")
    ap.add_argument("out")
    ap.add_argument("--videos", type=int, default=300)
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    k, n = (int(x) for x in a.shard.split("/"))
    vids = sorted(glob.glob(os.path.join(a.ucf, "**", "*.mp4"), recursive=True))
    rng = np.random.default_rng(0)
    vids = [vids[i] for i in rng.permutation(len(vids))[:a.videos]]
    vids = [v for i, v in enumerate(vids) if i % n == k]
    P = Pc.Perceiver(depth="b")
    rows = []
    for vi, v in enumerate(vids):
        cls = os.path.basename(v).split("_")[0].rstrip("0123456789") or "Normal"
        try:
            fr, fps = read_video(v, max_seconds=180)
        except Exception as e:
            rows.append(dict(video=os.path.basename(v), cls=cls, error=str(e)[:100]))
            continue
        nwin = max(1, min(a.windows, len(fr) // 100))
        starts = np.linspace(0, max(0, len(fr) - 100), nwin).astype(int)
        for s in starts:
            t = time.time()
            r = P(fr[s:s + 100])
            tracks = [tr for tr in r["tracks"] if tr["seen"] > 0.3]
            up = r["up"]
            tilt = float(np.degrees(np.arccos(np.clip(-up[1], -1, 1))))
            rows.append(dict(video=os.path.basename(v), cls=cls, start_s=float(s / 25), res=list(fr.shape[1:3]), src_fps=fps,
                             people=len(tracks), seen=[round(float(tr["seen"]), 2) for tr in tracks], tilt_deg=round(tilt, 1),
                             floor_vs_body=r["timing"].get("floor_vs_body_deg"), seconds=round(time.time() - t, 2)))
        if vi % 20 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] shard {k}: {vi}/{len(vids)} videos", flush=True)
    json.dump(rows, open(a.out, "w"), indent=0)
    print(f"done: {len(rows)} windows -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
