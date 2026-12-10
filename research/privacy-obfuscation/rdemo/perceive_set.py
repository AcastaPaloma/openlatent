"""Perceive every clip of a single-person rd set (train and test) with the real pipeline: training pairs for the
motion refiner (perceived joints vs the ground truth in extras/). ~/percep/venv311, one shard per GPU.

    python -m rdemo.perceive_set <rd_set_root> --shard 0/4 [--out perceived_all]

Writes <root>/<out>/<id>.npz: people (P,T,17,3) world joints (fused gravity, focal estimated, as on real video),
up, f. Existing files are skipped.
"""

import argparse
import json
import os
import time

import numpy as np

from . import perceive as Pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", default="perceived_all")
    a = ap.parse_args()
    k, n = (int(x) for x in a.shard.split("/"))
    out = os.path.join(a.root, a.out)
    os.makedirs(out, exist_ok=True)
    items = sorted(json.load(open(os.path.join(a.root, "dataset.json")))["items"], key=lambda it: it["id"])
    items = [it for i, it in enumerate(items) if i % n == k]
    P = Pc.Perceiver(depth="b")
    t0 = time.time()
    for i, it in enumerate(items):
        dst = os.path.join(out, it["id"] + ".npz")
        if os.path.exists(dst):
            continue
        fr = np.load(os.path.join(a.root, "src", it["id"] + ".npy"))
        r = P(fr)
        ppl = np.stack(r["people"]) if r["people"] else np.zeros((0, len(fr), 17, 3), np.float32)
        np.savez_compressed(dst + ".tmp.npz", people=ppl.astype(np.float32), up=r["up"], f=np.float32(r["f"]),
                            seen=np.array([t["seen"] for t in r["tracks"]], np.float32))
        os.replace(dst + ".tmp.npz", dst)
        if i % 200 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] shard {k}: {i}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"shard {k} done: {len(items)} items", flush=True)


if __name__ == "__main__":
    main()
