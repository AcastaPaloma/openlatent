"""Motion refiner: perceived canonical motion -> clean canonical motion, so text-motion retrieval (TMR) can read real
footage. Trained only on synthetic pairs (rdemo.perceive_set output vs ground truth), no action or identity labels, so
it keeps open vocabulary and learns nothing about who anyone is.

    python -m rdemo.refiner train <rd_root> --sets mv_random,mv_cross,mv_ownroom [--epochs 60] [--out refiner.pt]
    python -m rdemo.refiner eval  <rd_root> --sets mv_random --model refiner.pt       MPJPE before/after, test split

Pairs: both sides canonicalised by rdemo.skel (template bones, feet on the floor, start at the origin, facing +z);
the ground truth is then turned about the vertical to the perceived heading (TMR does not care about heading, and
learning it would waste capacity). Joints: H36M-17, 25 fps, 100 frames.
Model: residual dilated temporal conv net on 51 numbers per frame, predicting a correction to the input.
Loss: L1 on joints + L1 on velocities (perception jitter inflates velocities, which is what fooled TMR).
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from . import skel

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MIRROR = [0, 4, 5, 6, 1, 2, 3, 7, 8, 9, 10, 14, 15, 16, 11, 12, 13]  # H36M left <-> right


def _rot_y(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def yaw_align(src, dst):
    """Rotate src about the vertical (around its root path start) to best match dst, root-relative. (T,17,3) each."""
    a = (src - src[:, :1])[..., [0, 2]].reshape(-1, 2)
    b = (dst - dst[:, :1])[..., [0, 2]].reshape(-1, 2)
    num = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()
    den = (a * b).sum()
    th = np.arctan2(num, den)  # rotation taking a to b in the x-z plane (x->z positive)
    R = _rot_y(-th)
    return (src @ R.T).astype(np.float32)


def pairs(root, split=None):
    spec = json.load(open(os.path.join(root, "dataset.json")))
    X, Y, ids = [], [], []
    for it in spec["items"]:
        if split and it["split"] != split:
            continue
        p = os.path.join(root, "perceived_all", it["id"] + ".npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        if len(z["people"]) == 0:
            continue
        per = z["people"][int(np.argmax(z["seen"]))] if len(z["seen"]) else z["people"][0]
        gt = np.load(os.path.join(root, "extras", it["id"] + ".npz"))["joints3d"][0]
        if not (np.isfinite(per).all() and np.isfinite(gt).all()):
            continue
        cp = skel.canonicalize([per])[0]
        cg = yaw_align(skel.canonicalize([gt])[0], cp)
        X.append(cp)
        Y.append(cg)
        ids.append(it["id"])
    return np.stack(X), np.stack(Y), ids


def pairs_dir(d, split):
    """Real pairs written by rdemo.real3d (npz: per, gt, split)."""
    import glob
    X, Y = [], []
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(f)
        if str(z["split"]) != split or not (np.isfinite(z["per"]).all() and np.isfinite(z["gt"]).all()):
            continue
        cp = skel.canonicalize([z["per"]])[0]
        X.append(cp)
        Y.append(yaw_align(skel.canonicalize([z["gt"]])[0], cp))
    return (np.stack(X), np.stack(Y)) if X else (np.zeros((0, 100, 17, 3), np.float32),) * 2


class Refiner(nn.Module):
    """Works on body-relative pose + root velocity, not absolute positions: the perceived root path is unreliable
    (a panning camera hides travel; depth jitter adds fake travel), so the net predicts the root velocity from the
    whole body's motion (gait) and integrates it. -> robust to camera motion."""

    def __init__(self, ch=384, dil=(1, 2, 4, 8, 16, 1, 2, 4)):
        super().__init__()
        self.inp = nn.Conv1d(54, ch, 5, padding=2)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(ch, ch, 3, padding=d, dilation=d), nn.GroupNorm(8, ch), nn.GELU(),
                                                   nn.Conv1d(ch, ch, 1)) for d in dil])
        self.out = nn.Conv1d(ch, 54, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @staticmethod
    def split(x):
        """(B,T,17,3) absolute -> rel (B,T,17,3) root-relative, vel (B,T,3) root velocity (first frame = 0)."""
        rel = x - x[:, :, :1]
        vel = torch.cat([torch.zeros_like(x[:, :1, 0]), torch.diff(x[:, :, 0], dim=1)], 1)
        return rel, vel

    def forward(self, x, return_parts=False):
        B, T = x.shape[:2]
        rel, vel = self.split(x)
        feat = torch.cat([rel.reshape(B, T, 51), vel * 25], -1)  # velocity in m/s
        h = self.inp(feat.transpose(1, 2))
        for b in self.blocks:
            h = h + b(h)
        d = self.out(h).transpose(1, 2)
        rel_o = rel + d[..., :51].reshape(B, T, 17, 3)
        vel_o = (vel * 25 + d[..., 51:]) / 25
        root = x[:, :1, 0] + torch.cumsum(vel_o, 1) - vel_o[:, :1]
        out = rel_o - rel_o[:, :, :1] + root[:, :, None]
        return (out, rel_o, vel_o) if return_parts else out


def _augment(x, y, rng):
    th = rng.uniform(0, 2 * np.pi, len(x)).astype(np.float32)
    c, s = np.cos(th), np.sin(th)
    R = np.zeros((len(x), 3, 3), np.float32)
    R[:, 0, 0], R[:, 0, 2], R[:, 1, 1], R[:, 2, 0], R[:, 2, 2] = c, s, 1, -s, c
    x = np.einsum("bij,btkj->btki", R, x)
    y = np.einsum("bij,btkj->btki", R, y)
    m = rng.random(len(x)) < 0.5
    x[m] = x[m][:, :, MIRROR] * np.array([-1, 1, 1], np.float32)
    y[m] = y[m][:, :, MIRROR] * np.array([-1, 1, 1], np.float32)
    return x, y


def loss_fn(model, x, y):
    """body-relative joints + their velocities (jitter) + root velocity (travel), all in metres or m/s."""
    _, rel_o, vel_o = model(x, return_parts=True)
    rel_y, vel_y = Refiner.split(y)
    l_rel = (rel_o - rel_y).abs().mean()
    l_jit = (torch.diff(rel_o, dim=1) - torch.diff(rel_y, dim=1)).abs().mean() * 25
    l_vel = (vel_o - vel_y).abs().mean() * 25
    return l_rel + 0.2 * l_jit + 0.5 * l_vel


def train(rd, sets, epochs=60, out="refiner.pt", bs=64, seed=0, real_dirs=(), real_weight=3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xtr, Ytr, Xva, Yva = [], [], [], []
    for s in sets:
        a, b, _ = pairs(os.path.join(rd, s), "train")
        c, d, _ = pairs(os.path.join(rd, s), "test")
        Xtr.append(a), Ytr.append(b), Xva.append(c), Yva.append(d)
        print(f"{s}: {len(a)} train / {len(c)} test pairs", flush=True)
    for d in real_dirs:  # real pairs, repeated so they are not drowned by synthetic ones
        a, b = pairs_dir(d, "train")
        c, e = pairs_dir(d, "test")
        print(f"{d}: {len(a)} train / {len(c)} test real pairs (train x{real_weight})", flush=True)
        Xtr += [a] * real_weight
        Ytr += [b] * real_weight
        Xreal_va, Yreal_va = c, e
    Xtr, Ytr, Xva, Yva = (np.concatenate(v) for v in (Xtr, Ytr, Xva, Yva))
    m = Refiner().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    steps = epochs * (len(Xtr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    xv, yv = torch.from_numpy(Xva).to(DEV), torch.from_numpy(Yva).to(DEV)
    def errs(p):
        rel = float(((p - p[:, :, :1]) - (yv - yv[:, :, :1])).norm(dim=-1).mean())
        path = float((p[:, :, 0] - yv[:, :, 0]).norm(dim=-1).mean())
        return rel, path
    base = errs(xv)
    t0 = time.time()
    for ep in range(epochs):
        m.train()
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i + bs]
            x, y = _augment(Xtr[b].copy(), Ytr[b].copy(), rng)
            x, y = torch.from_numpy(x).to(DEV), torch.from_numpy(y).to(DEV)
            loss = loss_fn(m, x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if ep % 10 == 9 or ep == epochs - 1:
            m.eval()
            with torch.no_grad():
                err = errs(m(xv))
            print(f"epoch {ep + 1}/{epochs}: test body error {100 * err[0]:.1f} cm, root path error {100 * err[1]:.1f} cm "
                  f"(perceived {100 * base[0]:.1f} / {100 * base[1]:.1f} cm) ({time.time() - t0:.0f}s)", flush=True)
    res = dict(state=m.state_dict(), sets=sets, real_dirs=list(real_dirs), test_err=err, perceived_err=base)
    if real_dirs and len(Xreal_va):
        xr, yr = torch.from_numpy(Xreal_va).to(DEV), torch.from_numpy(Yreal_va).to(DEV)
        with torch.no_grad():
            pr = m(xr)
        f = lambda p: (100 * float(((p - p[:, :, :1]) - (yr - yr[:, :, :1])).norm(dim=-1).mean()), 100 * float((p[:, :, 0] - yr[:, :, 0]).norm(dim=-1).mean()))  # noqa: E731
        res["real_test"] = dict(perceived=f(xr), refined=f(pr), n=len(xr))
        print(f"REAL held-out sequences: body / root-path error perceived {f(xr)[0]:.1f} / {f(xr)[1]:.1f} cm -> refined "
              f"{f(pr)[0]:.1f} / {f(pr)[1]:.1f} cm ({len(xr)} pairs)", flush=True)
    torch.save(res, os.path.join(rd, out))
    print(f"saved {os.path.join(rd, out)}", flush=True)


def load(path):
    m = Refiner().to(DEV).eval()
    m.load_state_dict(torch.load(path, map_location=DEV, weights_only=False)["state"])
    return m


@torch.no_grad()
def refine(model, j):
    """canonical (T,17,3) -> refined canonical (T,17,3)."""
    return model(torch.from_numpy(np.ascontiguousarray(j, np.float32))[None].to(DEV))[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("rd")
    ap.add_argument("--sets", default="mv_random,mv_cross,mv_ownroom")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", default="refiner.pt")
    ap.add_argument("--real", default="", help="comma-separated rdemo.real3d pair dirs")
    a = ap.parse_args()
    train(a.rd, a.sets.split(","), a.epochs, a.out, real_dirs=[d for d in a.real.split(",") if d])


if __name__ == "__main__":
    main()
