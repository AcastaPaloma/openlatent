"""Build the robust-demo benchmarks from Kimodo motions (CPU, ~/klab/venv, PYTHONPATH=privacy-obfuscation).

    python -m rdemo.build <gen> <out> --sets mv_random,mv_cross,mv_ownroom,mv_none,mp [--workers 50]

Datasets (privharness format; frames 120x160 for the harness, 240x320 sources kept in src/ for perception work):

    mv_random   16 people x 6 KTH actions x 6 takes, each take filmed from 3 random cameras (any angle, -5..55 deg
                elevation, 3-7 m), random room per clip. Takes 0-3 train, 4-5 test. Headline privacy set.
    mv_cross    same motions; train takes filmed only from KTH-like cameras (side/front, eye level), test takes only
                from novel ones (high corner or behind). Does a method trained on one setup survive another?
    mv_ownroom  as mv_random, but each person always films in their own room (the KTH / Charades confound).
    mv_none     plain motions on a neutral body with shared looks (no identity channel): identity must be at chance.
    mp          2-3 people per scene, each doing their own action; secret = who is present (multilabel over 16),
                utility = which actions happen (multilabel over 6).

Every rendered clip of the same motion take shares `source`, so no take is on both sides of a split.

Arms materialised from ground truth (each its own dataset folder <set>__<arm>, harness profile/plan copied from the
raw set, evaluate with candidate `raw`):

    canon3d_gt          view-free 3D stick figure from the true 3D joints (rdemo.skel): upper bound for the real pipeline
    canon3d_gt_trueview same retargeted skeleton, drawn from the true camera: what view normalisation alone buys
"""

import argparse
import json
import os
import shutil
import time
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np

from . import scenes as SC

ACTIONS = ["boxing", "handclapping", "handwaving", "jogging", "running", "walking"]
TAKES, TEST_TAKES = 6, (4, 5)


def downsize(frames, k=2):
    T, H, W, C = frames.shape
    return frames.reshape(T, H // k, k, W // k, k, C).mean((2, 4)).astype(np.uint8)


def plan_set(name, gen, people, views=3):
    """-> list of scene jobs: dict(id, source, split, members=[...], cam, room, labels)."""
    jobs = []
    if name == "mp":
        r = SC.rng_for("mp-scenes")
        for s in range(900):
            split = "test" if s % 4 == 3 else "train"
            takes = TEST_TAKES if split == "test" else tuple(t for t in range(TAKES) if t not in TEST_TAKES)
            k = int(r.choice([2, 3]))
            pids = sorted(r.choice(len(people), k, replace=False).tolist())
            acts = [ACTIONS[int(r.integers(6))] for _ in pids]
            lay = SC.layout(r, acts)
            mem = [dict(pid=p, action=a, take=int(r.choice(takes)), heading=h, offset=o, kind="styled") for p, a, (h, o) in zip(pids, acts, lay)]
            jobs.append(dict(id=f"s{s:04d}", source=f"s{s:04d}", split=split, members=mem, cam=SC.draw_camera(r, "random"),
                             room=SC.draw_room(r)))
        return jobs
    for p in people:
        for ai, a in enumerate(ACTIONS):
            for t in range(TAKES):
                split = "test" if t in TEST_TAKES else "train"
                src = f"p{p.pid:02d}_{a}_t{t}"
                nviews = 1 if name == "mv_none" else views
                for v in range(nviews):
                    r = SC.rng_for(name, src, v)
                    kind = {"mv_cross": "novel" if split == "test" else "standard"}.get(name, "random")
                    cam = SC.draw_camera(r, kind)
                    room = SC.draw_room(SC.rng_for("room", p.pid) if name == "mv_ownroom" else r)
                    if name == "mv_ownroom":  # own room, but light, noise and compression still vary per clip
                        room.update(light=SC.draw_room(r)["light"], noise=float(r.uniform(1, 4)), jpeg=int(r.integers(45, 90)))
                    if a in SC.LOCOMOTION:
                        heading = float(r.choice([0.0, 180.0]) + r.uniform(-15, 15))
                    else:
                        heading = float(90.0 + r.uniform(-50, 50))
                    mem = [dict(pid=p.pid, action=a, take=t, heading=heading, offset=(0.0, 0.0),
                                kind="plain" if name == "mv_none" else "styled")]
                    jobs.append(dict(id=f"{src}_v{v}", source=src, split=split, members=mem, cam=cam, room=room))
    return jobs


_PEOPLE = None


def _init(people_path, variant):
    global _PEOPLE
    SC.init_worker()
    from kimodo_lab import personas as P
    ppl = P.load(people_path)
    _PEOPLE = {p.pid: (p.only() if variant == "none" else p) for p in ppl}


def _render(args):
    gen, root, job = args
    fr = os.path.join(root, "frames", job["id"] + ".npy")
    src = os.path.join(root, "src", job["id"] + ".npy")
    ex = os.path.join(root, "extras", job["id"] + ".npz")
    if all(os.path.exists(x) for x in (fr, src, ex)):
        return job["id"], 0.0
    t = time.time()
    mem = [dict(motion=os.path.join(gen, "motions", m["kind"], f"{m['pid']:02d}_{m['action']}_{m['take']}.npz"),
                persona=_PEOPLE[m["pid"]], heading=m["heading"], offset=m["offset"]) for m in job["members"]]
    frames, extras = SC.render_scene(mem, job["cam"], job["room"])
    for path, arr in ((src, frames), (fr, downsize(frames))):
        np.save(path + ".tmp.npy", arr)
        os.replace(path + ".tmp.npy", path)
    np.savez_compressed(ex + ".tmp.npz", **extras)
    os.replace(ex + ".tmp.npz", ex)
    return job["id"], time.time() - t


def build_set(name, gen, out, people, workers, log):
    from privharness import spec as S
    root = os.path.join(out, name)
    for d in ("frames", "src", "extras"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    jobs = plan_set(name, gen, people)
    json.dump(jobs, open(os.path.join(root, "scenes.json"), "w"), indent=0)
    t0, done = time.time(), 0
    variant = "none" if name == "mv_none" else "full"
    with Pool(workers, initializer=_init, initargs=(os.path.join(gen, "personas.json"), variant)) as pool:
        for _ in pool.imap_unordered(_render, [(gen, root, j) for j in jobs], chunksize=1):
            done += 1
            if done % 200 == 0 or done == len(jobs):
                log(f"{name}: {done}/{len(jobs)} rendered ({time.time() - t0:.0f}s)")
    pnames = [f"{p.pid:02d}-{p.name}" for p in people]
    n = int(SC.FPS * SC.SECONDS)
    items = []
    for j in jobs:
        if name == "mp":
            ids = [0] * len(people)
            acts = [0] * len(ACTIONS)
            for m in j["members"]:
                ids[m["pid"]] = 1
                acts[ACTIONS.index(m["action"])] = 1
            labels = dict(action=acts, identity=ids)
        else:
            m = j["members"][0]
            labels = dict(action=ACTIONS.index(m["action"]), identity=m["pid"])
        items.append(dict(id=j["id"], frames=f"frames/{j['id']}.npy", start=1, end=n, labels=labels,
                          groups=dict(source=j["source"]), split=j["split"]))
    kind = "multilabel" if name == "mp" else "multiclass"
    targets = [S.Target("action", "utility", kind, ACTIONS), S.Target("identity", "secret", kind, pnames)]
    spec = S.Spec(name=f"rd_{name}", modality="video", size=[120, 160], channels=3, fps=SC.FPS, targets=targets,
                  groups=["source"], items=items,
                  meta=dict(source="Synthetic: Kimodo-SOMA-RP-v1 motions on SOMA-X bodies (rdemo, multi-view)",
                            licence="Kimodo weights: NVIDIA Open Model License; SOMA-X: Apache-2.0", set=name,
                            note="see rdemo/build.py docstring"))
    w = spec.validate()
    spec.save(root)
    log(f"{name}: {len(items)} items -> {root} {w or ''}")
    return root


# ------------------------------------------------------------------------------------------------ ground-truth arms
def _arm(args):
    root, arm_root, item, arm = args
    out = os.path.join(arm_root, item["frames"])
    if os.path.exists(out):
        return
    from . import skel
    ex = np.load(os.path.join(root, "extras", item["id"] + ".npz"))
    people = list(ex["joints3d"])
    H, W = 120, 160
    if arm in ("canon3d_gt", "canon3d_lift"):  # same renderer; on KTH the extras hold perceived joints
        fr, _ = skel.render_canonical(people, H, W)
    elif arm == "canon3d_gt_trueview":
        # retarget only (no yaw/translation change) so the true camera still frames it, drawn from the true camera
        rt = [skel.retarget(j) for j in people]
        cams = list(zip(ex["cam_eye"], ex["cam_R"]))
        f = float(ex["cam_f"]) * H / int(ex["H"])
        proj = [skel.project(j, cams, f, H, W) for j in rt]
        fr = skel.draw([p[0] for p in proj], H, W, depth=[p[1] for p in proj])
    else:
        raise ValueError(arm)
    np.save(out + ".tmp.npy", fr)
    os.replace(out + ".tmp.npy", out)


def build_arm(root, arm, workers, log):
    arm_root = root.rstrip("/") + "__" + arm
    os.makedirs(os.path.join(arm_root, "frames"), exist_ok=True)
    spec = json.load(open(os.path.join(root, "dataset.json")))
    with Pool(workers) as pool:
        pool.map(_arm, [(root, arm_root, it, arm) for it in spec["items"]], chunksize=8)
    spec["name"] = spec["name"] + "__" + arm
    spec.setdefault("meta", {})["arm"] = arm
    json.dump(spec, open(os.path.join(arm_root, "dataset.json"), "w"), indent=1)
    log(f"arm {arm}: {len(spec['items'])} items -> {arm_root}")
    return arm_root


def copy_plan(root, arm_root):
    """The arm is evaluated as released data: same targets, protocols and attackers as the raw set."""
    for fn in ("profile.json", "plan.json"):
        shutil.copy(os.path.join(root, fn), os.path.join(arm_root, fn))


def main():
    from kimodo_lab import personas as P
    ap = argparse.ArgumentParser()
    ap.add_argument("gen")
    ap.add_argument("out")
    ap.add_argument("--sets", default="mv_random,mv_cross,mv_ownroom,mv_none,mp")
    ap.add_argument("--arms", default="canon3d_gt,canon3d_gt_trueview")
    ap.add_argument("--workers", type=int, default=50)
    ap.add_argument("--arms-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        open(os.path.join(a.out, "build.log"), "a").write(line + "\n")

    people = P.load(os.path.join(a.gen, "personas.json"))
    for s in a.sets.split(","):
        root = os.path.join(a.out, s) if a.arms_only else build_set(s, a.gen, a.out, people, a.workers, log)
        for arm in filter(None, a.arms.split(",")):
            build_arm(root, arm, a.workers, log)


if __name__ == "__main__":
    main()
