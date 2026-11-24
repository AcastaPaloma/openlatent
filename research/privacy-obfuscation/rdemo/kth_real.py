"""Real footage: KTH through the real perception pipeline into the robust-demo format (~/percep/venv311).

    python -m rdemo.kth_real <kth_root> <out_root> [--every 1]

<kth_root> is ppv.kth's decoded layout (frames/<video>.npy grayscale 120x160, meta.csv). Every labelled subsequence
becomes one 4 s item (100 frames from its start, the last frame held if shorter), split like the earlier KTH runs
(Ilic et al. video-level split, ppv.kth.split "ilic"); identity = the 25 people, action = KTH's 6.

Written in the rd layout so every other rdemo tool runs unchanged:
    frames/<id>.npy    the raw clip, RGB 120x160 (reference arm)
    extras/<id>.npz    joints3d (1, T, 17, 3): PERCEIVED world joints (rdemo.perceive, fused gravity), no ground truth
    scenes.json        members [{action}] (the true label; only used by oracle re-performance), source = video
    dataset.json       privharness spec
So `rdemo.build --arms-only --arms canon3d_lift` gives the view-free stick of the perceived motion, and
`rdemo.recognise --model <synthetic recogniser>` + `rdemo.resynth --action pred` the real end-to-end chain.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ppv import kth  # noqa: E402

from . import perceive as Pc  # noqa: E402

T = 100


def clip(frames, start, end):
    x = frames[start - 1:min(end, start - 1 + T)]
    if len(x) < T:
        x = np.concatenate([x, np.repeat(x[-1:], T - len(x), 0)])
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kth_root")
    ap.add_argument("out")
    a = ap.parse_args()
    for d in ("frames", "extras"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    rows = kth.load_meta(a.kth_root)
    tr, te = kth.split(rows, "ilic")
    test = {(r["video"], r["seq"]) for r in te}
    P = Pc.Perceiver(depth="b")
    items, scenes, t0, miss = [], [], time.time(), 0
    cache = {}
    for n, r in enumerate(rows):
        iid = f"{r['video']}_s{r['seq']}"
        fr_p, ex_p = os.path.join(a.out, "frames", iid + ".npy"), os.path.join(a.out, "extras", iid + ".npz")
        if not (os.path.exists(fr_p) and os.path.exists(ex_p)):
            if r["video"] not in cache:
                cache = {r["video"]: np.load(os.path.join(a.kth_root, "frames", r["video"] + ".npy"))}
            g = clip(cache[r["video"]], r["start"], r["end"])
            rgb = np.repeat(g[..., None], 3, -1)
            big = np.repeat(np.repeat(rgb, 2, 1), 2, 2)  # 240x320 for the detector and DepthPro2
            res = P(big)
            if res["tracks"]:
                k = int(np.argmax([tr_["seen"] * np.ptp(tr_["kp"][:, :, 1], axis=1).mean() for tr_ in res["tracks"]]))
                j = res["people"][k][None]
            else:
                j = np.full((1, T, 17, 3), np.nan, np.float32)
                miss += 1
            np.savez_compressed(ex_p + ".tmp.npz", joints3d=j.astype(np.float32), up=res["up"], f=np.float32(res["f"]),
                                n_tracks=np.int32(len(res["tracks"])))
            os.replace(ex_p + ".tmp.npz", ex_p)
            np.save(fr_p + ".tmp.npy", rgb)
            os.replace(fr_p + ".tmp.npy", fr_p)
        ok = np.isfinite(np.load(ex_p)["joints3d"]).all()
        if not ok:
            continue  # nobody detected: the item cannot be released by any skeleton arm, so it is left out everywhere
        split = "test" if (r["video"], r["seq"]) in test else "train"
        items.append(dict(id=iid, frames=f"frames/{iid}.npy", start=1, end=T,
                          labels=dict(action=kth.ACTIONS.index(r["action"]), identity=r["person"] - 1),
                          groups=dict(source=r["video"]), split=split))
        scenes.append(dict(id=iid, source=r["video"], split=split, members=[dict(action=r["action"])], cam={}))
        if n % 100 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(rows)} ({time.time() - t0:.0f}s, {miss} without a person)", flush=True)
    from privharness import spec as S
    targets = [S.Target("action", "utility", "multiclass", kth.ACTIONS),
               S.Target("identity", "secret", "multiclass", [f"person{i:02d}" for i in range(1, 26)])]
    spec = S.Spec(name="rd_kth", modality="video", size=[120, 160], channels=3, fps=25.0, targets=targets, groups=["source"],
                  items=items, meta=dict(source="KTH (Schuldt et al. 2004), Ilic split, perceived joints (rdemo.perceive)",
                                         note=f"{miss} of {len(rows)} subsequences had no detected person and are left out"))
    spec.validate()
    spec.save(a.out)
    json.dump(scenes, open(os.path.join(a.out, "scenes.json"), "w"), indent=0)
    print(f"done: {len(items)} items ({miss} without a person) -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
