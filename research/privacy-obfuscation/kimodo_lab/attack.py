"""Small retrained attackers: one tiny 3D CNN per (variant, obfuscator, target), trained on the obfuscated train takes,
scored on the held-out take. GPU host; each run takes about a minute.

This complements privharness: it covers the ground-truth obfuscators (oracle silhouette, canonical stick figure) the
harness cannot run, and its weights are small enough to ship to the laptop demo. It is one attacker family with one
seed, so its privacy numbers are optimistic; the harness numbers (several families, worst case) are the reference.

    python -m kimodo_lab.attack <datasets_root> <out_dir> [--variants full,...] [--views raw,...] [--seeds 0]
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import obfuscate as O

CLIP, STRIDE, SIZE = 32, 2, (60, 80)


class Tiny3D(nn.Module):
    def __init__(self, n, ch=(24, 48, 96, 160)):
        super().__init__()
        layers, cin = [], 3
        for i, c in enumerate(ch):
            k, s = ((3, 5, 5), (1, 2, 2)) if i == 0 else (3, 2)
            layers += [nn.Conv3d(cin, c, k, s, padding=tuple(x // 2 for x in (k if isinstance(k, tuple) else (k,) * 3)), bias=False),
                       nn.BatchNorm3d(c), nn.ReLU(inplace=True)]
            cin = c
        self.f = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(cin, n))

    def forward(self, x):  # x (B,3,T,H,W) in [0,1]
        return self.head(self.f(x - 0.5).mean((2, 3, 4)))


def load_view(root, view, names):
    """All items of a dataset under one obfuscator -> uint8 (N,T,h,w,3), labels, splits."""
    spec = json.load(open(os.path.join(root, "dataset.json")))
    X, ya, yi, split = [], [], [], []
    for it in spec["items"]:
        fr = np.load(os.path.join(root, it["frames"]))
        ex = dict(np.load(os.path.join(root, it["frames"].replace("frames/", "extras/").replace(".npy", ".npz"))))
        o = O.apply(view, fr, ex, names)
        o = torch.from_numpy(o).permute(0, 3, 1, 2).float()
        o = F.interpolate(o, size=SIZE, mode="area").round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
        X.append(o)
        ya.append(it["labels"]["action"])
        yi.append(it["labels"]["identity"])
        split.append(it["split"])
    return np.stack(X), np.array(ya), np.array(yi), np.array(split), spec


def _batch(X, idx, starts, flip, dev):
    t = np.arange(CLIP) * STRIDE
    x = np.stack([X[i, s + t] for i, s in zip(idx, starts)])  # (B,T,h,w,3)
    x = torch.from_numpy(x).to(dev).float().div_(255).permute(0, 4, 1, 2, 3)
    if flip is not None:
        x[flip] = x[flip].flip(-1)
    return x


def train_eval(X, y, split, n, seed=0, epochs=40, dev="cuda", log=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = np.nonzero(split == "train")[0], np.nonzero(split == "test")[0]
    m = Tiny3D(n).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=0.05)
    steps = epochs * ((len(tr) + 15) // 16)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    span = X.shape[1] - (CLIP - 1) * STRIDE
    for ep in range(epochs):
        m.train()
        perm = rng.permutation(tr)
        for b in range(0, len(perm), 16):
            idx = perm[b:b + 16]
            x = _batch(X, idx, rng.integers(0, span, len(idx)), torch.from_numpy(rng.random(len(idx)) < 0.5), dev)
            x = x * torch.empty(len(idx), 1, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
            loss = F.cross_entropy(m(x), torch.from_numpy(y[idx]).to(dev), label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    m.eval()
    with torch.no_grad():
        logits = 0
        for s in np.linspace(0, span - 1, 3).astype(int):  # three temporal crops, probabilities averaged
            logits = logits + torch.cat([m(_batch(X, te[b:b + 32], [s] * len(te[b:b + 32]), None, dev)) for b in range(0, len(te), 32)]).softmax(1)
    pred = logits.argmax(1).cpu().numpy()
    acc = float((pred == y[te]).mean())
    # bootstrap over test clips
    boots = [float((pred[i] == y[te][i]).mean()) for i in (rng.integers(0, len(te), len(te)) for _ in range(1000))]
    return m, acc, [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], logits.cpu().numpy()


def main():
    from .body import REGIONS  # noqa: F401  (import check only)
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets")
    ap.add_argument("out")
    ap.add_argument("--variants", default="full,body,style,habit,look,none")
    ap.add_argument("--views", default=",".join(O.CATALOGUE))
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--save-models", default="full", help="variants whose models are kept for the demo")
    ap.add_argument("--prefix", default="kimodo")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res_path = os.path.join(a.out, "attack_results.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    names = json.load(open(os.path.join(os.path.dirname(__file__), "joint_names.json")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for v in a.variants.split(","):
        root = os.path.join(a.datasets, f"{a.prefix}_{v}")
        for view in a.views.split(","):
            tag = v if a.prefix == "kimodo" else f"{a.prefix.removeprefix('kimodo_')}_{v}"
            todo = [(tgt, s) for tgt in ("identity", "action") for s in a.seeds.split(",") if f"{tag}/{view}/{tgt}/s{s}" not in res]
            if not todo:
                continue
            t0 = time.time()
            X, ya, yi, split, spec = load_view(root, view, names)
            for tgt, s in todo:
                y, n = (yi, len(spec["targets"][1]["classes"])) if tgt == "identity" else (ya, len(spec["targets"][0]["classes"]))
                m, acc, ci, logits = train_eval(X, y, split, n, int(s), a.epochs, dev)
                key = f"{tag}/{view}/{tgt}/s{s}"
                res[key] = dict(acc=acc, ci=ci, chance=1.0 / n, n_test=int((split == "test").sum()))
                if v in a.save_models.split(",") and s == "0":
                    d = os.path.join(a.out, "models")
                    os.makedirs(d, exist_ok=True)
                    torch.save({k: t.half() for k, t in m.state_dict().items()}, os.path.join(d, f"{view}_{tgt}.pt"))
                tmp = res_path + ".tmp"
                json.dump(res, open(tmp, "w"), indent=1)
                os.replace(tmp, res_path)
                print(f"[{time.strftime('%H:%M:%S')}] {key}: {acc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] chance {1 / n:.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
