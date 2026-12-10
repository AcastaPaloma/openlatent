"""Real footage, hard case: Charades through the real perception pipeline into the robust-demo format
(~/percep/venv311; one shard per GPU).

    python -m rdemo.charades_real perceive <charades_dir> <out_root> --shard 0/4
    python -m rdemo.charades_real merge    <charades_dir> <out_root>

Charades (Sigurdsson et al. 2016; non-commercial research licence): people film themselves at home, so the room is
tied to the person, as in mv_ownroom. Each video gives one 4 s item, seconds 4-8 (skips the start), at 25 fps.
    identity  the actor (`subject`), kept only for actors with >= 6 usable videos; split per actor, ~70/30 by hash, so
              every actor is on both sides (identity is classified over the same people)
    action    multilabel over the 157 classes active anywhere in the window (temporal annotations)
Same layout as rdemo/kth_real.py: frames/ (raw RGB 120x160 resized, aspect not kept), extras/ (perceived world
joints of the most-seen track), scenes.json, dataset.json. Videos with nobody tracked are left out of every arm.
"""

import argparse
import csv
import hashlib
import json
import os
import time

import numpy as np

T, T0 = 100, 100  # 4 s window starting at 4 s (25 fps)


def annotations(cdir):
    rows = []
    for split in ("train", "test"):
        for r in csv.DictReader(open(os.path.join(cdir, "Charades", f"Charades_v1_{split}.csv"))):
            acts = []
            for a in filter(None, r["actions"].split(";")):
                c, s, e = a.split()
                if float(s) < (T0 + T) / 25.0 and float(e) > T0 / 25.0:
                    acts.append(int(c[1:]))
            rows.append(dict(id=r["id"], subject=r["subject"], scene=r["scene"], actions=sorted(set(acts)), length=float(r["length"] or 0)))
    return rows


def perceive(cdir, out, shard):
    from PIL import Image

    from . import perceive as Pc
    from .demo.pipeline import read_video
    k, n = (int(x) for x in shard.split("/"))
    for d in ("frames", "extras"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    rows = [r for r in annotations(cdir) if r["length"] >= (T0 + T) / 25.0]
    rows = [r for i, r in enumerate(sorted(rows, key=lambda r: r["id"])) if i % n == k]
    P = Pc.Perceiver(depth="b")
    t0, miss = time.time(), 0
    for i, r in enumerate(rows):
        ex_p = os.path.join(out, "extras", r["id"] + ".npz")
        if os.path.exists(ex_p):
            continue
        try:
            fr, _ = read_video(os.path.join(cdir, "Charades_v1_480", r["id"] + ".mp4"), max_seconds=(T0 + T) / 25.0 + 0.2)
        except Exception as e:  # unreadable video: record and move on
            np.savez_compressed(ex_p, joints3d=np.full((1, T, 17, 3), np.nan, np.float32), error=str(e))
            continue
        win = fr[T0:T0 + T] if len(fr) >= T0 + 25 else fr[-T:]  # short decodes: the last 4 s instead of seconds 4-8
        if len(win) < 25:  # under a second of video: nothing to release
            np.savez_compressed(ex_p, joints3d=np.full((1, T, 17, 3), np.nan, np.float32), error=f"{len(fr)} frames")
            continue
        if len(win) < T:
            win = np.concatenate([win, np.repeat(win[-1:], T - len(win), 0)])
        res = P(win)
        if res["tracks"]:
            j = res["people"][int(np.argmax([t["seen"] * np.ptp(t["kp"][:, :, 1], axis=1).mean() for t in res["tracks"]]))][None]
        else:
            j = np.full((1, T, 17, 3), np.nan, np.float32)
            miss += 1
        small = np.stack([np.asarray(Image.fromarray(f).resize((160, 120), Image.BILINEAR)) for f in win])
        np.save(os.path.join(out, "frames", r["id"] + ".npy"), small)
        np.savez_compressed(ex_p + ".tmp.npz", joints3d=j.astype(np.float32), up=res["up"], f=np.float32(res["f"]),
                            n_tracks=np.int32(len(res["tracks"])))
        os.replace(ex_p + ".tmp.npz", ex_p)
        if i % 100 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] shard {k}: {i}/{len(rows)} ({time.time() - t0:.0f}s, {miss} without a person)", flush=True)
    print(f"shard {k} done: {len(rows)} videos, {miss} without a person", flush=True)


def merge(cdir, out, min_videos=6):
    from privharness import spec as S
    rows = annotations(cdir)
    ok = []
    for r in rows:
        p = os.path.join(out, "extras", r["id"] + ".npz")
        if os.path.exists(p) and os.path.exists(os.path.join(out, "frames", r["id"] + ".npy")) and np.isfinite(np.load(p)["joints3d"]).all():
            ok.append(r)
    count = {}
    for r in ok:
        count[r["subject"]] = count.get(r["subject"], 0) + 1
    ok = [r for r in ok if count[r["subject"]] >= min_videos]
    subjects = sorted({r["subject"] for r in ok})
    items, scenes = [], []
    for r in ok:
        split = "test" if int(hashlib.sha256(f"charades:{r['id']}".encode()).hexdigest(), 16) % 10 < 3 else "train"
        acts = [0] * 157
        for c in r["actions"]:
            acts[c] = 1
        items.append(dict(id=r["id"], frames=f"frames/{r['id']}.npy", start=1, end=T,
                          labels=dict(action=acts, identity=subjects.index(r["subject"])), groups=dict(source=r["id"], scene=r["scene"]),
                          split=split))
        scenes.append(dict(id=r["id"], source=r["id"], split=split, members=[dict(action=None)], cam={}))
    classes = [ln.split(" ", 1)[1].strip() for ln in open(os.path.join(cdir, "Charades", "Charades_v1_classes.txt"))]
    targets = [S.Target("action", "utility", "multilabel", classes),
               S.Target("identity", "secret", "multiclass", subjects)]
    spec = S.Spec(name="rd_charades", modality="video", size=[120, 160], channels=3, fps=25.0, targets=targets,
                  groups=["source", "scene"], items=items,
                  meta=dict(source="Charades v1 480p (Sigurdsson et al. 2016), seconds 4-8, perceived joints (rdemo.perceive)",
                            licence="Charades: non-commercial research use", note=f"actors with >= {min_videos} usable videos"))
    print(spec.validate())
    spec.save(out)
    json.dump(scenes, open(os.path.join(out, "scenes.json"), "w"), indent=0)
    print(f"merged: {len(items)} items, {len(subjects)} actors -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["perceive", "merge"])
    ap.add_argument("cdir")
    ap.add_argument("out")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    perceive(a.cdir, a.out, a.shard) if a.cmd == "perceive" else merge(a.cdir, a.out)


if __name__ == "__main__":
    main()
