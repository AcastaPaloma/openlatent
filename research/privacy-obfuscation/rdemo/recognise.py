"""Action recogniser on canonical 3D joints: replaces the true label in Kimodo re-performance (system python, GPU).

Every person in every item gets a predicted action. Predictions are cross-fitted so no item is labelled by a model
that trained on its own take: train-split sources are split into 2 folds by hash (each fold predicted by a model
trained on the other fold), test items by a model trained on the whole train split.

    python -m rdemo.recognise <rd_set_root> [--source gt]       -> <root>/actions_pred_<source>.json {item: [action, ...]}

The model (kimodo_lab.traces TCN on rdemo.skel canonical joints, KTH's 6 actions) is saved next to it, so the same
recogniser can be applied to perceived joints of real video.
"""

import argparse
import hashlib
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from kimodo_lab.traces import _net, features

from . import skel

ACTIONS = ["boxing", "handclapping", "handwaving", "jogging", "running", "walking"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def fit(X, y, epochs=60, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    Xn = torch.from_numpy((X - mu) / sd).float().to(DEV)
    Y = torch.from_numpy(y).long().to(DEV)
    m = _net(X.shape[-1], len(ACTIONS)).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.05)
    steps = epochs * max(1, len(X) // 32)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    for _ in range(epochs):
        m.train()
        for b in np.array_split(rng.permutation(len(X)), max(1, len(X) // 32)):
            s = int(rng.integers(0, 20))
            loss = F.cross_entropy(m(Xn[b][:, s:s + 80]), Y[b], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    m.eval()
    return m, mu, sd


@torch.no_grad()
def predict(model, X):
    m, mu, sd = model
    Xn = torch.from_numpy((X - mu) / sd).float().to(DEV)
    return sum(m(Xn[:, s:s + 80]).softmax(1) for s in (0, 10, 20)).argmax(1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--source", default="gt", choices=["gt"])
    ap.add_argument("--tag", default=None, help="write actions_pred_<tag>.json / recogniser_<tag>.pt instead of <source>")
    ap.add_argument("--model", default=None, help="apply this saved recogniser to every item (no training), e.g. the one "
                                                   "trained on synthetic people, applied to real footage")
    a = ap.parse_args()
    tag = a.tag or a.source
    spec = json.load(open(os.path.join(a.root, "dataset.json")))
    scenes = {j["id"]: j for j in json.load(open(os.path.join(a.root, "scenes.json")))}
    rows = []  # (item id, member k, source, split, features, label)
    for it in spec["items"]:
        sc = scenes[it["id"]]
        J = np.load(os.path.join(a.root, "extras", it["id"] + ".npz"))["joints3d"]
        for k, (mem, j) in enumerate(zip(sc["members"], J)):
            rows.append((it["id"], k, sc["source"], it["split"], features(skel.canonicalize([j])[0]), ACTIONS.index(mem["action"])))
    X = np.stack([r[4] for r in rows])
    y = np.array([r[5] for r in rows])
    split = np.array([r[3] for r in rows])
    fold = np.array([int(hashlib.sha256(r[2].encode()).hexdigest(), 16) % 2 for r in rows])
    pred = np.full(len(rows), -1)
    tr = split == "train"
    if a.model:
        ck = torch.load(a.model, map_location="cpu", weights_only=False)
        net = _net(ck["cin"], len(ACTIONS)).to(DEV)
        net.load_state_dict(ck["state"])
        net.eval()
        pred = predict((net, ck["mu"], ck["sd"]), X)
        out = {}
        for r, p_ in zip(rows, pred):
            out.setdefault(r[0], []).append(ACTIONS[int(p_)])
        json.dump(out, open(os.path.join(a.root, f"actions_pred_{tag}.json"), "w"))
        for s_ in ("train", "test"):
            k = split == s_
            print(f"{os.path.basename(a.root)} recogniser from {a.model} ({s_}): {100 * (pred[k] == y[k]).mean():.1f}% of {k.sum()} people")
        return
    for f in (0, 1):
        m = fit(X[tr & (fold != f)], y[tr & (fold != f)])
        pred[tr & (fold == f)] = predict(m, X[tr & (fold == f)])
    m = fit(X[tr], y[tr])
    pred[~tr] = predict(m, X[~tr])
    torch.save(dict(state=m[0].state_dict(), mu=m[1], sd=m[2], actions=ACTIONS, cin=X.shape[-1]),
               os.path.join(a.root, f"recogniser_{tag}.pt"))
    out = {}
    for r, p in zip(rows, pred):
        out.setdefault(r[0], []).append(ACTIONS[int(p)])
    json.dump(out, open(os.path.join(a.root, f"actions_pred_{tag}.json"), "w"))
    for s in ("train", "test"):
        k = split == s
        print(f"{os.path.basename(a.root)} recogniser ({s}, cross-fitted): {100 * (pred[k] == y[k]).mean():.1f}% of {k.sum()} people")


if __name__ == "__main__":
    main()
