"""Strongest attacker on a stick-figure release: read the 3D joints directly.

A stick-figure video can be lifted back to 3D, so the worst case for any canonical stick is an attacker handed the
canonical 3D joints themselves. A temporal conv net (kimodo_lab.traces) is trained per seed on the train split and
tested on the test split, for identity and for the action (utility of the same release).

    python -m rdemo.traceattack <rd_set_root> [--seeds 0,1,2] [--variants world_gt,canon_gt,canon_lift_depth]

Variants:  world_gt          true joints in the world frame (no disguise: the reference for this attacker)
           canon_gt          rdemo.skel.canonicalize(true joints): what canon3d_gt releases
           resynth_gt        Kimodo re-performance of the canonical path + true action on a neutral body
           resynth_pred      the same with the action from rdemo.recognise (cross-fitted)
           canon_lift_<g>    canonicalised perceived joints (rdemo.perceive, gravity g), test items that were perceived
Single-person sets only (one skeleton per item).
"""

import argparse
import json
import os

import numpy as np

from kimodo_lab.traces import features, train_eval

from . import skel


def load(root, variant, items):
    X, keep = [], []
    for i, it in enumerate(items):
        if variant.startswith("resynth"):  # Kimodo re-performance, already canonical (rdemo.resynth --joints-only)
            p = os.path.join(root.rstrip("/") + "__" + variant, "joints", it["id"] + ".npz")
            if not os.path.exists(p):
                continue
            X.append(features(np.load(p)["people"][0]))
            keep.append(i)
            continue
        if variant.startswith("canon_lift"):
            p = os.path.join(root, "perceived_" + variant.split("_")[-1], it["id"] + ".npz")
            if not os.path.exists(p):
                continue
            ppl = np.load(p)["people"]
            if len(ppl) == 0:
                continue
            j = ppl[0]
        else:
            j = np.load(os.path.join(root, "extras", it["id"] + ".npz"))["joints3d"][0]
        if variant != "world_gt":
            j = skel.canonicalize([j])[0]
        X.append(features(j))
        keep.append(i)
    return np.stack(X), keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--variants", default="world_gt,canon_gt")
    a = ap.parse_args()
    spec = json.load(open(os.path.join(a.root, "dataset.json")))
    items = spec["items"]
    out_path = os.path.join(a.root, "traceattack.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for v in a.variants.split(","):
        X, keep = load(a.root, v, items)
        its = [items[i] for i in keep]
        tr = np.array([k for k, it in enumerate(its) if it["split"] == "train"])
        te = np.array([k for k, it in enumerate(its) if it["split"] == "test"])
        if v.startswith("canon_lift"):  # perceived items are test-only: train on ground-truth canonical traces
            Xg, keep_g = load(a.root, "canon_gt", items)
            itg = [items[i] for i in keep_g]
            trg = [k for k, it in enumerate(itg) if it["split"] == "train"]
            X = np.concatenate([Xg[trg], X[te]])
            its = [itg[k] for k in trg] + [its[k] for k in te]
            tr, te = np.arange(len(trg)), np.arange(len(trg), len(its))
        r = {}
        ncls = {t["name"]: len(t["classes"]) for t in spec["targets"]}
        multiclass = [t["name"] for t in spec["targets"] if t["kind"] == "multiclass"]  # the TCN head is single-label
        for target, n in ((t, ncls[t]) for t in ("identity", "action") if t in multiclass):
            y = np.array([it["labels"][target] for it in its])
            accs = [train_eval(X, y, tr, te, n, seed=int(s)) for s in a.seeds.split(",")]
            r[target] = dict(acc=[100 * x[0] for x in accs], ci=[[100 * c for c in x[1]] for x in accs],
                             mean=float(np.mean([100 * x[0] for x in accs])), n_train=int(len(tr)), n_test=int(len(te)))
            print(f"{os.path.basename(a.root)} {v} {target}: {r[target]['mean']:.1f} "
                  f"(seeds {[round(100 * x[0], 1) for x in accs]}; chance {100 / n:.1f})", flush=True)
        res[v] = r
        json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
