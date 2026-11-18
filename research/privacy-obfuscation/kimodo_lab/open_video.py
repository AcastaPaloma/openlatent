"""Video level for the open-set motions: render every open-prompt motion (calibrated camera: realism + zoom) into a
privharness dataset. Utility target = the prompt (40 classes), secret = identity (24 people); take 0 train, take 1
test. privharness' cross_utility protocol then holds out a third of the prompts: identity on unseen movements.

    python -m kimodo_lab.open_video <gen_open> <datasets_root> [--workers 26]   -> <datasets_root>/kimodo_open_full
"""

import argparse
import json
import os
import time
from dataclasses import asdict
from multiprocessing import Pool

from . import build as Bd


def main():
    from privharness import spec as S

    from . import personas as P
    from .open_prompts import OPEN
    ap = argparse.ArgumentParser()
    ap.add_argument("gen")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=26)
    a = ap.parse_args()
    people = P.load(os.path.join(a.gen, "personas.json"))
    root = os.path.join(a.out, "kimodo_open_full")
    for sub in ("frames", "extras"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    items, jobs = [], []
    for p in people:
        for ai, act in enumerate(OPEN):
            for t in (0, 1):
                mp = os.path.join(a.gen, "motions", "styled", f"{p.pid:02d}_{act}_{t}.npz")
                if not os.path.exists(mp):
                    continue
                cid = f"p{p.pid:02d}_{act}_t{t}"
                fr = f"frames/{cid}.npy"
                # locomotion-style heading for every clip: open prompts mix travelling and in-place movement
                jobs.append((mp, asdict(p), Bd.nuisance(f"open:{cid}", "walking", realism=True, zoom=0.25), os.path.join(root, fr)))
                items.append(dict(id=cid, frames=fr, start=1, end=int(Bd.FPS * Bd.SECONDS), labels=dict(action=ai, identity=p.pid),
                                  groups=dict(source=cid, take=f"t{t}"), split="test" if t == 1 else "train"))
    t0 = time.time()
    with Pool(a.workers, initializer=Bd._init) as pool:
        for i, _ in enumerate(pool.imap_unordered(Bd._job, jobs, chunksize=2), 1):
            if i % 200 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(jobs)} rendered ({time.time() - t0:.0f}s)", flush=True)
    targets = [S.Target("action", "utility", "multiclass", list(OPEN)),
               S.Target("identity", "secret", "multiclass", [f"{p.pid:02d}-{p.name}" for p in people])]
    spec = S.Spec(name="kimodo_open_full", modality="video", size=[120, 160], channels=3, fps=Bd.FPS, targets=targets,
                  groups=["source", "take"], items=items,
                  meta=dict(source="Kimodo open-prompt motions (kimodo_lab/open_prompts.py) on the subtle roster, "
                                   "camera realism + zoom +-25%", note="utility target = the prompt (40 classes)"))
    spec.validate()
    spec.save(root)
    json.dump([asdict(p) for p in people], open(os.path.join(root, "personas.json"), "w"), indent=1)
    print(f"kimodo_open_full: {len(items)} items", flush=True)


if __name__ == "__main__":
    main()
