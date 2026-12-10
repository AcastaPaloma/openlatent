"""Trace-level disguises: filters on the 3D joint traces themselves (what mocap or a 3D pose estimator yields),
attacked by a temporal network, on open-set Kimodo motions (open_prompts.OPEN). GPU host, kimodo env.

    python -m kimodo_lab.traces extract <gen_open> <out>     persona traces + neutral-body traces (CPU pool)
    python -m kimodo_lab.traces attack  <out>                 filters x {identity within, identity cross-prompt,
                                                              prompt within} + TMR text->motion retrieval

Traces are world-space joints in metres (y up), each clip turned to face +x and started at the origin, 25 fps, 4 s.
No camera: nothing here depends on rendering. Features keep absolute scale (hips height, limb extents), so stature
stays readable unless a filter removes it.
"""

import argparse
import hashlib
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from . import build as Bd

FPS, SECONDS = 25.0, 4.0
ENDS = ["Hips", "Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot"]


def _extract(args):
    from . import body as B
    from .personas import Persona
    mpath, pdict, out = args
    if os.path.exists(out):
        return 0
    b, p = Bd._BODY, Persona(**pdict)
    m = B.load_motion(mpath)
    loc, root = B.orient(m["local"], m["root"], b, 0.0)
    loc = b.apply_habit(loc, root, p.habit)
    loc, root = b.retime(loc, root, m["fps"], FPS, SECONDS, p.habit["tempo"])
    _, j = b.skin(loc, root, p)
    jc, _, _ = Bd.canonical_joints(b, loc, root, p, j)
    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, true=j.astype(np.float16), canon=jc.astype(np.float16))
    os.replace(tmp, out)
    return 1


def extract(gen, out, workers=24):
    from .open_prompts import OPEN
    from .personas import Persona  # noqa: F401
    people = json.load(open(os.path.join(gen, "personas.json")))
    os.makedirs(os.path.join(out, "traces"), exist_ok=True)
    jobs, items = [], []
    for d in people:
        for ai, a in enumerate(OPEN):
            for t in (0, 1):
                mp = os.path.join(gen, "motions", "styled", f"{d['pid']:02d}_{a}_{t}.npz")
                if not os.path.exists(mp):
                    continue
                cid = f"p{d['pid']:02d}_{a}_t{t}"
                jobs.append((mp, d, os.path.join(out, "traces", f"{cid}.npz")))
                items.append(dict(id=cid, pid=d["pid"], prompt=ai, take=t))
    with Pool(workers, initializer=Bd._init) as pool:
        n = sum(pool.imap_unordered(_extract, jobs, chunksize=4))
    json.dump(dict(items=items, prompts=list(OPEN), people=[d["name"] for d in people],
                   joint_names=json.load(open(os.path.join(os.path.dirname(__file__), "joint_names.json")))),
              open(os.path.join(out, "index.json"), "w"))
    print(f"{n} traces extracted, {len(items)} items", flush=True)


# ------------------------------------------------------------------ filters (on (T,J,3) metres)
def _idx(names, keep):
    return [names.index(k) for k in keep]


def make_filters(names):
    from scipy.ndimage import gaussian_filter1d
    ends = _idx(names, ENDS)
    hips = names.index("Hips")

    def smooth(x):
        return gaussian_filter1d(x, 4.0, axis=0)

    def noise(x, key):
        r = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
        return x + r.normal(0, 0.03, x.shape)

    return {
        "raw": lambda d, k: d["true"],
        "canon": lambda d, k: d["canon"],
        "smooth": lambda d, k: smooth(d["true"]),
        "noise3cm": lambda d, k: noise(d["true"], k),
        "ends": lambda d, k: d["true"][:, ends],
        "path": lambda d, k: d["true"][:, [hips]] * np.array([1.0, 0.0, 1.0]),
        "canon_smooth_ends": lambda d, k: smooth(d["canon"])[:, ends],
    }


def features(x):
    """(T,K,3) -> (T, 3K+6): joints relative to the first joint (root/hips), plus that joint's absolute position
    (height above the floor, path) and velocity. Absolute scale throughout."""
    ref = x[:, :1]
    rel = (x - ref).reshape(len(x), -1)
    vel = np.diff(ref[:, 0], axis=0, prepend=ref[:1, 0]) * FPS
    return np.concatenate([rel, ref[:, 0], vel], 1).astype(np.float32)


# ------------------------------------------------------------------ attacker
def _net(cin, n):
    import torch.nn as nn

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            ch = [cin, 128, 128, 192, 256]
            layers = []
            for i in range(4):
                layers += [nn.Conv1d(ch[i], ch[i + 1], 5, stride=1 if i == 0 else 2, padding=2), nn.BatchNorm1d(ch[i + 1]),
                           nn.ReLU(inplace=True)]
            self.f = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(ch[-1], n))

        def forward(self, x):  # (B,T,C)
            return self.head(self.f(x.transpose(1, 2)).mean(-1))
    return TCN()


def train_eval(X, y, tr, te, n, seed=0, epochs=60, dev="cuda"):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu, sd = X[tr].reshape(-1, X.shape[-1]).mean(0), X[tr].reshape(-1, X.shape[-1]).std(0) + 1e-6
    Xn = torch.from_numpy((X - mu) / sd).float().to(dev)
    Y = torch.from_numpy(y).long().to(dev)
    m = _net(X.shape[-1], n).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.05)
    steps = epochs * ((len(tr) + 31) // 32)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    for _ in range(epochs):
        m.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 32)):
            x = Xn[b]
            s = int(rng.integers(0, 20))  # random temporal crop of 80 frames
            loss = F.cross_entropy(m(x[:, s:s + 80]), Y[b], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    m.eval()
    with torch.no_grad():
        p = sum(m(Xn[te][:, s:s + 80]).softmax(1) for s in (0, 10, 20)).argmax(1).cpu().numpy()
    acc = float((p == y[te]).mean())
    boots = [float((p[i] == y[te][i]).mean()) for i in (rng.integers(0, len(te), len(te)) for _ in range(1000))]
    return acc, [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def tmr_retrieval(index, data, filt_name, filt, out_dir, dev="cuda"):
    """Zero-shot utility: rank the 40 prompt texts for each held-out trace with Kimodo's TMR; R@1 and R@5."""
    import torch
    from kimodo.model.load_model import load_model

    from .open_prompts import OPEN
    global _TMR
    if "_TMR" not in globals():
        # TMR keeps its LLM in `raw_text_encoder` and its learned text head in `text_encoder`: passing an encoder to
        # load_model would overwrite the head, so load it the normal way (local LLM2Vec via TEXT_ENCODERS_DIR)
        os.environ.setdefault("TEXT_ENCODER_MODE", "local")
        tmr = load_model("TMR-SOMA-RP-v1", device=dev, default_family="TMR")
        texts = [f"A person {v}." for v in OPEN.values()]
        with torch.no_grad():
            temb = tmr.encode_raw_text(texts, unit_vector=True)
        _TMR = (tmr, temb)
    tmr, temb = _TMR
    from kimodo.skeleton import SOMASkeleton77
    names77 = list(SOMASkeleton77().bone_order_names)
    pub = index["joint_names"]
    sel = [pub.index(n) for n in names77]
    te = [i for i, it in enumerate(index["items"]) if it["take"] == 1]
    r1 = r5 = 0
    for i in te:
        x = filt(data[i], index["items"][i]["id"])
        if x.shape[1] != len(pub):
            return None  # TMR needs the full skeleton
        j = torch.from_numpy(np.ascontiguousarray(x[:, sel])).float().to(dev)
        with torch.no_grad():
            memb = tmr.encode_motion(j, unit_vector=True)
        sims = (memb.reshape(1, -1) @ temb.reshape(temb.shape[0], -1).T)[0]  # encode_motion may return unbatched
        rank = int((sims > sims[index["items"][i]["prompt"]]).sum())
        r1 += rank < 1
        r5 += rank < 5
    return dict(r1=r1 / len(te), r5=r5 / len(te), n=len(te))


def attack(out, seeds=(0,), epochs=60):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    index = json.load(open(os.path.join(out, "index.json")))
    items = index["items"]
    data = [dict(np.load(os.path.join(out, "traces", f"{it['id']}.npz"))) for it in items]
    data = [{k: v.astype(np.float32) for k, v in d.items()} for d in data]
    pid = np.array([it["pid"] for it in items])
    prm = np.array([it["prompt"] for it in items])
    take = np.array([it["take"] for it in items])
    n_id, n_pr = len(index["people"]), len(index["prompts"])
    held = set(np.random.default_rng(0).permutation(n_pr)[: n_pr // 3].tolist())
    unseen = np.array([p in held for p in prm])
    protocols = {"identity_within": (pid, np.nonzero(take == 0)[0], np.nonzero(take == 1)[0], n_id),
                 "identity_cross_prompt": (pid, np.nonzero(~unseen)[0], np.nonzero(unseen)[0], n_id),
                 "prompt_within": (prm, np.nonzero(take == 0)[0], np.nonzero(take == 1)[0], n_pr)}
    path = os.path.join(out, "trace_results.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    filters = make_filters(index["joint_names"])
    for name, f in filters.items():
        X = None
        for proto, (y, tr, te, n) in protocols.items():
            for s in seeds:
                key = f"{name}/{proto}/s{s}"
                if key in res:
                    continue
                if X is None:
                    X = np.stack([features(f(d, it["id"])) for d, it in zip(data, items)])
                t = time.time()
                acc, ci = train_eval(X, y, tr, te, n, s, epochs, dev)
                res[key] = dict(acc=acc, ci=ci, chance=1 / n, n_test=int(len(te)))
                json.dump(res, open(path + ".tmp", "w"), indent=1)
                os.replace(path + ".tmp", path)
                print(f"[{time.strftime('%H:%M:%S')}] {key}: {acc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] chance {1 / n:.3f} ({time.time() - t:.0f}s)", flush=True)
        key = f"{name}/tmr"
        if key not in res or "error" in (res[key] or {}):  # retry failed TMR passes
            try:
                r = tmr_retrieval(index, data, name, f, out, dev)
            except Exception as e:  # utility extra: never let it stop the attacker grid
                import traceback
                traceback.print_exc()
                r = dict(error=f"{type(e).__name__}: {e}")
            res[key] = r
            json.dump(res, open(path + ".tmp", "w"), indent=1)
            os.replace(path + ".tmp", path)
            print(f"[{time.strftime('%H:%M:%S')}] {key}: {r}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "attack"])
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seeds", default="0")
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a.a, a.b, a.workers)
    else:
        attack(a.a, tuple(int(s) for s in a.seeds.split(",")))


if __name__ == "__main__":
    main()
