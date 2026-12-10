"""Kimodo as the anonymiser: re-synthesise each observed motion from sparse constraints on a neutral body.

The observed motion is what a camera would see of persona p (styled Kimodo motion + p's habits + p's tempo + p's
stride length). The anonymiser keeps only
    root   the hips' ground-plane path every 3rd frame                      (where the person went)
    hands  + both hands' positions/orientations every 0.5 s                  (what the hands did)
plus the action as text, and asks Kimodo for a new motion on a neutral body with no habits. Output datasets
kimodo_rs_root / kimodo_rs_hands carry the true identity labels, so attackers measure what identity the
constraints still carry. The action text is the TRUE label (an oracle action recogniser): utility numbers are an
upper bound, identity numbers are what this experiment is about.

    python -m kimodo_lab.resynth <gen_out> <datasets_root> [--modes root,hands] [--steps 50]
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from .build import FPS, SECONDS, nuisance

MODES = {"root": dict(hands=False), "hands": dict(hands=True)}


def observed(body, motion, persona):
    """Persona's observed motion at 30 fps for SECONDS: habits, tempo, stride scaled by leg length."""
    loc = body.apply_habit(motion["local"], motion["root"], persona.habit)
    loc, root = body.retime(loc, motion["root"], motion["fps"], 30.0, SECONDS, persona.habit["tempo"])
    body._set_identity(persona)
    s = body._hip / body._neutral_hip
    root = root.copy()
    root[:, [0, 2]] = root[0, [0, 2]] + (root[:, [0, 2]] - root[0, [0, 2]]) * s
    root[:, 1] *= s
    return loc, root


def constraints(model, local77, root, hands, every_root=3, every_hand=15):
    from kimodo.constraints import LeftHandConstraintSet, RightHandConstraintSet, Root2DConstraintSet
    from kimodo.skeleton import SOMASkeleton77, global_rots_to_local_rots
    dev = next(model.parameters()).device if hasattr(model, "parameters") else "cpu"
    sk = type(model.skeleton)()  # CPU twin of the model's skeleton (the model's own stays on its device)
    sk77 = SOMASkeleton77()
    g77, _, _ = sk77.fk(torch.as_tensor(local77), torch.as_tensor(root))
    sl = sk.get_skel_slice(sk77)
    loc = global_rots_to_local_rots(g77[:, sl], sk)
    gr, gp, _ = sk.fk(loc, torch.as_tensor(root))
    T = len(root)
    r2 = torch.as_tensor(root[:, [0, 2]])
    fr = torch.arange(0, T, every_root)
    cs = [Root2DConstraintSet(sk, fr, r2[fr])]
    if hands:
        fh = torch.arange(every_hand // 2, T, every_hand)
        for C in (LeftHandConstraintSet, RightHandConstraintSet):
            cs.append(C(sk, fh, gp[fh], gr[fh], r2[fh]))
    for c in cs:
        c.to(device=dev)
        c.skeleton = model.skeleton
    return cs


def main():
    from . import body as B
    from . import build as Bd
    from . import personas as P
    from .generate import ACTIONS, _seed, load_kimodo, postprocess_available, save_motion
    ap = argparse.ArgumentParser()
    ap.add_argument("gen")
    ap.add_argument("out")
    ap.add_argument("--modes", default="root,hands")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--takes", type=int, default=4)
    ap.add_argument("--test-takes", default="3")
    ap.add_argument("--limit", type=int, default=None, help="only the first N clips (smoke test)")
    a = ap.parse_args()
    people = P.load(os.path.join(a.gen, "personas.json"))
    test_takes = {int(x) for x in a.test_takes.split(",")}
    model, _ = load_kimodo(os.path.join(a.gen, "text"), with_llm=False)  # every action prompt is already cached
    Bd._init()
    body = Bd._BODY
    neutral = people[0].only()
    log_path = os.path.join(a.out, "resynth.log")

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        open(log_path, "a").write(line + "\n")

    from privharness import spec as S
    for mode in a.modes.split(","):
        root_dir = os.path.join(a.out, f"kimodo_rs_{mode}")
        for sub in ("frames", "extras", "motions"):
            os.makedirs(os.path.join(root_dir, sub), exist_ok=True)
        items, n, t0 = [], 0, time.time()
        for p in people:
            for ai, (act, phrase) in enumerate(ACTIONS.items()):
                for t in range(a.takes):
                    if a.limit is not None and n >= a.limit:
                        break
                    n += 1
                    cid = f"p{p.pid:02d}_{act}_t{t}"
                    mp = os.path.join(root_dir, "motions", f"{cid}.npz")
                    fr = os.path.join(root_dir, "frames", f"{cid}.npy")
                    if not os.path.exists(mp):
                        m = B.load_motion(os.path.join(a.gen, "motions", "styled", f"{p.pid:02d}_{act}_{t}.npz"))
                        loc, root = observed(body, m, p)
                        cs = constraints(model, loc, root, MODES[mode]["hands"])
                        torch.manual_seed(_seed("resynth", mode, cid))
                        out = model([f"A person {phrase}."], len(root), constraint_lst=cs, num_denoising_steps=a.steps,
                                    num_samples=1, post_processing=postprocess_available(), return_numpy=True)
                        save_motion(mp, out, 0, dict(source=cid, mode=mode, steps=a.steps))
                    if not os.path.exists(fr):
                        Bd.render_one(mp, neutral, nuisance(f"rs_{mode}:{cid}", act), fr,
                                      extras_path=fr.replace("/frames/", "/extras/").replace(".npy", ".npz"))
                    items.append(dict(id=cid, frames=f"frames/{cid}.npy", start=1, end=int(FPS * SECONDS),
                                      labels=dict(action=ai, identity=p.pid), groups=dict(source=cid, take=f"t{t}"),
                                      split="test" if t in test_takes else "train"))
                    if n % 50 == 0:
                        log(f"rs_{mode}: {n} clips ({time.time() - t0:.0f}s)")
        targets = [S.Target("action", "utility", "multiclass", list(ACTIONS)),
                   S.Target("identity", "secret", "multiclass", [f"{p.pid:02d}-{p.name}" for p in people])]
        spec = S.Spec(name=f"kimodo_rs_{mode}", modality="video", size=[120, 160], channels=3, fps=FPS, targets=targets,
                      groups=["source", "take"], items=items,
                      meta=dict(source="Kimodo re-synthesis of kimodo_full motions (kimodo_lab/resynth.py)", mode=mode,
                                note="action text = true label (oracle recogniser)"))
        spec.validate()
        spec.save(root_dir)
        log(f"rs_{mode}: dataset with {len(items)} items")


if __name__ == "__main__":
    main()
