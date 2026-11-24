"""Kimodo re-performance: the style-removal arm (GPU, ~/klab/venv, PYTHONPATH=privacy-obfuscation).

The view-free stick figure (rdemo.skel) keeps how a person moves, and that still identifies them (mp round 1:
73.8 mAP for who is present, chance 15.6). Re-performance keeps only
    the path    the canonical pelvis' ground-plane track, every 3rd frame at 30 fps (where the person went)
    the action  as text ("A person walks forward."); the TRUE label here (oracle recogniser), so utility is an
                upper bound and identity is what this measures
and asks Kimodo for a new motion along that path on a neutral body with no habits, drawn by the same renderer
(one tile per person). Every person in every scene is re-performed independently.

    python -m rdemo.resynth <rd_set_root> [--source gt] [--steps 50]
writes <root>__resynth_<source>/ (frames, motions, dataset.json); evaluate with candidate `raw` after
`python -m rdemo.run arm-plan <root> <arm_root>` (system python).

Views of one take share their motion (the canonical path does not depend on the camera), so mv sets re-perform
each take once.
"""

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from . import skel

FPS_IN, SECONDS, FPS_K = 25.0, 4.0, 30.0


def _seed(*parts):
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:4], "little")


def path30(j):
    """Canonical (T,17,3) at 25 fps -> (120,3) pelvis positions at 30 fps."""
    t_in = np.arange(len(j)) / FPS_IN
    t_out = np.arange(int(FPS_K * SECONDS)) / FPS_K
    return np.stack([np.interp(t_out, t_in, j[:, 0, k]) for k in range(3)], 1).astype(np.float32)


def root_constraints(model, root, every=3):
    from kimodo.constraints import Root2DConstraintSet
    dev = next(model.parameters()).device if hasattr(model, "parameters") else "cpu"
    sk = type(model.skeleton)()
    r2 = torch.as_tensor(root[:, [0, 2]])
    fr = torch.arange(0, len(root), every)
    c = Root2DConstraintSet(sk, fr, r2[fr])
    c.to(device=dev)
    c.skeleton = model.skeleton
    return [c]


def main():
    from kimodo_lab import body as B
    from kimodo_lab import personas as P
    from kimodo_lab.generate import ACTIONS, load_kimodo, postprocess_available, save_motion
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--source", default="gt", choices=["gt"])
    ap.add_argument("--action", default="oracle", choices=["oracle", "pred"],
                    help="action text: true label, or rdemo.recognise's cross-fitted prediction (arm __resynth_pred)")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--pred-tag", default=None, help="read actions_pred_<tag>.json and write arm __resynth_pred_<tag>")
    ap.add_argument("--gen", default=os.path.expanduser("~/klab/gen"))
    ap.add_argument("--joints-only", action="store_true",
                    help="no generation: save each item's re-performed canonical joints to <arm>/joints/ (for rdemo.traceattack)")
    a = ap.parse_args()
    root = a.root.rstrip("/")
    arm = f"resynth_{a.source}" if a.action == "oracle" else ("resynth_pred" + (f"_{a.pred_tag}" if a.pred_tag else ""))
    out = f"{root}__{arm}"
    oracle_out = f"{root}__resynth_{a.source}"
    pred = (json.load(open(os.path.join(root, f"actions_pred_{a.pred_tag or a.source}.json"))) if a.action == "pred" else None)
    for d in ("frames", "motions"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    spec = json.load(open(os.path.join(root, "dataset.json")))
    scenes = {j["id"]: j for j in json.load(open(os.path.join(root, "scenes.json")))}
    if a.joints_only:
        save_joints(out, spec, scenes, a.gen)
        return
    model, _ = load_kimodo(os.path.join(a.gen, "text"), with_llm=False)  # plain action prompts are cached
    body = B.Body()
    neutral = P.load(os.path.join(a.gen, "personas.json"))[0].only()
    phrases = dict(ACTIONS)
    log_path = os.path.join(out, "resynth.log")

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        open(log_path, "a").write(line + "\n")

    t0 = time.time()
    for n, it in enumerate(spec["items"]):
        fr_path = os.path.join(out, it["frames"])
        if os.path.exists(fr_path):
            continue
        sc = scenes[it["id"]]
        ex = np.load(os.path.join(root, "extras", it["id"] + ".npz"))
        people = []
        for k, (mem, j) in enumerate(zip(sc["members"], ex["joints3d"])):
            key = f"{sc['source']}_m{k}"  # views of one take share it
            act = mem["action"] if pred is None else pred[it["id"]][k]
            mp = os.path.join(out, "motions", key + ".npz")
            same = os.path.join(oracle_out, "motions", key + ".npz")
            if pred is not None and act == mem["action"] and os.path.exists(same) and not os.path.exists(mp):
                os.symlink(same, mp)  # identical path and prompt: the oracle motion is this motion
            if not os.path.exists(mp):
                can = skel.canonicalize([j])[0]
                r = path30(can)
                torch.manual_seed(_seed("rd-resynth", key))
                o = model([f"A person {phrases[act]}."], len(r), constraint_lst=root_constraints(model, r),
                          num_denoising_steps=a.steps, num_samples=1, post_processing=postprocess_available(), return_numpy=True)
                save_motion(mp, o, 0, dict(source=key, action=act, steps=a.steps))
            m = B.load_motion(mp)
            loc, rt = body.retime(m["local"], m["root"], m["fps"], FPS_IN, SECONDS, 1.0)
            _, jj = body.skin(loc, rt, neutral)
            people.append(skel.from_soma(jj, body.joint_names))
        frames, _ = skel.render_canonical(people, 120, 160)
        np.save(fr_path + ".tmp.npy", frames)
        os.replace(fr_path + ".tmp.npy", fr_path)
        if n % 100 == 0:
            log(f"{n}/{len(spec['items'])} items ({time.time() - t0:.0f}s)")
    spec["name"] += f"__{arm}"
    spec.setdefault("meta", {}).update(arm=arm, note=f"Kimodo re-performance, {a.action} action text")
    json.dump(spec, open(os.path.join(out, "dataset.json"), "w"), indent=1)
    log(f"done: {len(spec['items'])} items -> {out}")


def save_joints(out, spec, scenes, gen):
    from kimodo_lab import body as B
    from kimodo_lab import personas as P
    body = B.Body()
    neutral = P.load(os.path.join(gen, "personas.json"))[0].only()
    os.makedirs(os.path.join(out, "joints"), exist_ok=True)
    done = 0
    for it in spec["items"]:
        sc = scenes[it["id"]]
        dst = os.path.join(out, "joints", it["id"] + ".npz")
        keys = [f"{sc['source']}_m{k}" for k in range(len(sc["members"]))]
        mps = [os.path.join(out, "motions", k + ".npz") for k in keys]
        if os.path.exists(dst) or not all(os.path.exists(m) for m in mps):
            continue
        people = []
        for mp in mps:
            m = B.load_motion(mp)
            loc, rt = body.retime(m["local"], m["root"], m["fps"], FPS_IN, SECONDS, 1.0)
            _, jj = body.skin(loc, rt, neutral)
            people.append(skel.canonicalize([skel.from_soma(jj, body.joint_names)])[0])
        np.savez_compressed(dst, people=np.stack(people))
        done += 1
    print(f"saved re-performed joints for {done} items -> {out}/joints", flush=True)


if __name__ == "__main__":
    main()
