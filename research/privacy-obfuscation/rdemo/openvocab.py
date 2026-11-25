"""Open-vocabulary action recognition for re-performance: Kimodo's TMR (text-motion retrieval) over a prompt bank.
GPU, ~/percep/venv311 (Kimodo installed), TEXT_ENCODERS_DIR=~/klab/te (Llama-3-8B-Instruct via the hash-checked
mirror, approved by the user 2026-11-24).

    python -m rdemo.openvocab embed                        Kimodo text cache + TMR text embeddings for the bank
    python -m rdemo.openvocab bench <rd_set_root> [--max 400] [--joints extras|perceived_fused]

The bank (`bank()`): KTH's 6 prompts (identical to the generation prompts, so their Kimodo embeddings are already
cached), the 40 open prompts of kimodo_lab, and Charades' 157 action classes as "A person ...". TMR embeds a motion and
every prompt in one space; the recognised action is the nearest prompt, which is also the text Kimodo re-performs.

TMR reads SOMA-30 joint positions at 30 fps. Our joints are H36M-17 at 25 fps (perceived, or ground truth mapped to
H36M), so `to_soma30` fills SOMA-30: mapped joints copied, spine/neck/clavicle joints interpolated along bones,
hand ends and toes extended from forearm / facing direction. This is an approximation; `bench` measures its cost.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from . import skel

GEN = os.path.expanduser(os.environ.get("RDEMO_GEN", "~/klab/gen"))
from .perceive import DEV  # noqa: E402  (one device choice for the whole pipeline)
CHARADES_CLASSES = os.path.join(GEN, "charades_classes.txt")


def bank():
    """-> list of (key, prompt). Keys: kth:<action>, open:<name>, charades:<cNNN>."""
    from kimodo_lab.generate import ACTIONS
    from kimodo_lab.open_prompts import OPEN
    out = [(f"kth:{k}", f"A person {v}.") for k, v in ACTIONS.items()]
    out += [(f"open:{k}", f"A person {v}.") for k, v in OPEN.items()]
    if os.path.exists(CHARADES_CLASSES):
        for ln in open(CHARADES_CLASSES):
            c, name = ln.strip().split(" ", 1)
            out.append((f"charades:{c}", f"A person is {name[0].lower() + name[1:]}."))
    return out


SOMA30 = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "Jaw", "LeftEye", "RightEye", "LeftShoulder", "LeftArm",
          "LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd", "RightShoulder", "RightArm", "RightForeArm",
          "RightHand", "RightHandThumbEnd", "RightHandMiddleEnd", "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "RightLeg",
          "RightShin", "RightFoot", "RightToeBase"]


def to_soma30(j, fps_in=25.0, fps_out=30.0):
    """(T,17,3) H36M metres y-up -> (T',30,3) SOMA-30 at fps_out (names as kimodo SOMASkeleton30)."""
    t_in = np.arange(len(j)) / fps_in
    t_out = np.arange(int(round(len(j) / fps_in * fps_out))) / fps_out
    j = np.stack([[np.interp(t_out, t_in, j[:, k, c]) for c in range(3)] for k in range(17)]).transpose(2, 0, 1)
    lerp = lambda a, b, w: a + (b - a) * w  # noqa: E731
    f = skel.facing(j)[:, None]  # (T,1,3)
    P = {}
    P["Hips"], P["Spine2"], P["Neck1"], P["Head"] = j[:, 0], j[:, 7], j[:, 8], j[:, 9]
    P["Spine1"] = lerp(j[:, 0], j[:, 7], 0.5)
    P["Chest"] = lerp(j[:, 7], j[:, 8], 0.5)
    P["Neck2"] = lerp(j[:, 8], j[:, 9], 0.5)
    P["Jaw"] = j[:, 9] + f[:, 0] * 0.06 - np.array([0, 0.05, 0])
    eye_c = lerp(j[:, 9], j[:, 10], 0.5) + f[:, 0] * 0.08
    across = j[:, 11] - j[:, 14]
    across /= np.linalg.norm(across, axis=-1, keepdims=True) + 1e-9
    P["LeftEye"], P["RightEye"] = eye_c + across * 0.03, eye_c - across * 0.03
    for side, (sh, el, wr) in (("Left", (11, 12, 13)), ("Right", (14, 15, 16))):
        P[f"{side}Shoulder"] = lerp(j[:, 8], j[:, sh], 0.45)
        P[f"{side}Arm"], P[f"{side}ForeArm"], P[f"{side}Hand"] = j[:, sh], j[:, el], j[:, wr]
        d = j[:, wr] - j[:, el]
        d /= np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9
        P[f"{side}HandMiddleEnd"] = j[:, wr] + d * 0.17
        P[f"{side}HandThumbEnd"] = j[:, wr] + d * 0.09 + f[:, 0] * 0.03
    for side, (hp, kn, an) in (("Left", (4, 5, 6)), ("Right", (1, 2, 3))):
        P[f"{side}Leg"], P[f"{side}Shin"], P[f"{side}Foot"] = j[:, hp], j[:, kn], j[:, an]
        toe = j[:, an] + f[:, 0] * 0.14
        toe[:, 1] = np.minimum(toe[:, 1], j[:, an, 1]) - 0.05
        P[f"{side}ToeBase"] = toe
    return np.stack([P[n] for n in SOMA30], 1).astype(np.float32)


class _ModuleText(torch.nn.Module):
    """TMR keeps its text encoder as a child nn.Module; this wraps kimodo_lab's CachedText (cached LLM2Vec embeddings,
    no Llama) so it can stand in."""

    def __init__(self, cached):
        super().__init__()
        self.cached = cached

    def forward(self, *a, **k):
        return self.cached(*a, **k)


class TMRRecogniser:
    def __init__(self, keys=None):
        os.environ.setdefault("TEXT_ENCODER_MODE", "local")
        os.environ.setdefault("TEXT_ENCODERS_DIR", os.path.expanduser("~/klab/te"))
        from kimodo.model.load_model import load_model
        from kimodo.skeleton.definitions import SOMASkeleton30
        self.dev = "cpu" if DEV == "mps" else DEV  # TMR uses float64, which Apple MPS lacks
        text = None
        if not os.path.isdir(os.environ["TEXT_ENCODERS_DIR"]):
            # no Llama-3 here (e.g. the laptop): Kimodo's cached prompt embeddings stand in for the text encoder; they
            # cover all 203 bank prompts (rdemo.openvocab embed), so only unseen sentences would need the encoder
            from kimodo_lab.generate import CachedText
            text = _ModuleText(CachedText(os.path.join(GEN, "text"), None))
        self.tmr = load_model("TMR-SOMA-RP-v1", device=self.dev, default_family="TMR", text_encoder=text)
        self.sk30 = SOMASkeleton30()
        b = bank()
        if keys is not None:
            b = [x for x in b if any(x[0].startswith(k) for k in keys)]
        self.keys, self.prompts = [k for k, _ in b], [p for _, p in b]
        cache = os.path.join(GEN, "tmr_bank.npz")
        if os.path.exists(cache) and list(np.load(cache)["prompts"]) == self.prompts:
            self.temb = torch.from_numpy(np.load(cache)["emb"]).to(self.dev)
        else:
            with torch.no_grad():
                self.temb = self.tmr.encode_raw_text(self.prompts, unit_vector=True).reshape(len(self.prompts), -1)
            np.savez(cache, prompts=np.array(self.prompts), emb=self.temb.float().cpu().numpy())

    @torch.no_grad()
    def __call__(self, j_h36m, subset=None):
        """(T,17,3) -> list of (key, prompt, cosine) best first; `subset`: only keys starting with these prefixes."""
        x = torch.from_numpy(to_soma30(j_h36m)).float().to(self.dev)[None]
        m = self.tmr.encode_motion(x, original_skeleton=self.sk30, unit_vector=True).reshape(1, -1)
        sims = (m @ self.temb.T.to(m.dtype))[0].float().cpu().numpy()
        idx = [i for i, k in enumerate(self.keys) if subset is None or any(k.startswith(s) for s in subset)]
        order = sorted(idx, key=lambda i: -sims[i])
        return [(self.keys[i], self.prompts[i], float(sims[i])) for i in order]


def embed():
    """Kimodo LLM2Vec embeddings for every bank prompt (so re-performance can use any of them) + TMR text bank."""
    from kimodo_lab.generate import load_kimodo
    os.environ.setdefault("TEXT_ENCODERS_DIR", os.path.expanduser("~/klab/te"))
    _, text = load_kimodo(os.path.join(GEN, "text"), with_llm=True)
    prompts = [p for _, p in bank()]
    t = time.time()
    text(prompts)
    print(f"kimodo text cache: {len(text.index)} prompts ({time.time() - t:.0f}s)", flush=True)
    del _, text
    torch.cuda.empty_cache()
    TMRRecogniser()
    print(f"TMR bank: {len(prompts)} prompts -> {GEN}/tmr_bank.npz", flush=True)


def smooth(j, sigma=0.0, root_sigma=0.0):
    """Temporal Gaussian smoothing of (T,J,3) joints (sigma in frames; 0 = off). root_sigma smooths only the pelvis'
    ground-plane path (the body moves rigidly with it): perceived depth makes the root wander on real footage."""
    from scipy.ndimage import gaussian_filter1d
    j = j.copy()
    if root_sigma > 0:
        r = j[:, 0, [0, 2]]
        j[:, :, [0, 2]] += (gaussian_filter1d(r, root_sigma, axis=0, mode="nearest") - r)[:, None]
    if sigma > 0:
        j = gaussian_filter1d(j, sigma, axis=0, mode="nearest")
    return j.astype(np.float32)


def bench(root, n_max=400, joints="extras", sigma=0.0, root_sigma=0.0, refiner=None):
    """Zero-shot TMR recognition on an rd set with KTH-style labels: accuracy among the 6 KTH prompts and rank of the
    true KTH prompt among the whole bank."""
    from kimodo_lab.generate import ACTIONS
    spec = json.load(open(os.path.join(root, "dataset.json")))
    acts = next(t for t in spec["targets"] if t["name"] == "action")["classes"]
    items = [it for it in spec["items"] if it["split"] == "test"]
    items = [items[i] for i in np.random.default_rng(0).permutation(len(items))[:n_max]]
    R = TMRRecogniser()
    ref = None
    if refiner:
        from .refiner import load, refine
        ref = load(refiner)
    hit6 = hit1 = hit5 = n = 0
    conf = np.zeros((6, 6), int)
    for it in items:
        if joints.startswith("gemx:"):
            # GEM-X output, its H36M-17 joints at 25 fps through the same canonicalise -> SOMA-30 path as ours (and
            # the refiner). Feeding its raw world SOMA-77 to TMR natively collapsed to "walking" (18% among 6 on KTH):
            # TMR wants the canonical frame (JOURNAL 2026-11-25 09:15)
            p = os.path.join(joints[5:], it["id"] + ".npz")
            if not os.path.exists(p) or "h36m" not in np.load(p).files:
                continue
            J = np.load(p)["h36m"]
        elif joints == "extras":
            J = np.load(os.path.join(root, "extras", it["id"] + ".npz"))["joints3d"][0]
        else:
            p = os.path.join(root, joints, it["id"] + ".npz")
            if not os.path.exists(p):
                continue
            ppl = np.load(p)["people"]
            if len(ppl) == 0:
                continue
            J = ppl[0]
        if not np.isfinite(J).all():
            continue
        J = smooth(skel.canonicalize([J])[0], sigma, root_sigma)
        if ref is not None:
            J = refine(ref, J)
        true = f"kth:{acts[it['labels']['action']]}"
        r6 = R(J, subset=["kth:"])
        rk = R(J)
        pred6 = r6[0][0]
        hit6 += pred6 == true
        conf[list(ACTIONS).index(true[4:]), list(ACTIONS).index(pred6[4:])] += 1
        rank = [k for k, _, _ in rk].index(true)
        hit1 += rank < 1
        hit5 += rank < 5
        n += 1
    res = dict(n=n, top1_among_kth6=hit6 / n, top1_bank=hit1 / n, top5_bank=hit5 / n, bank=len(R.keys), confusion=conf.tolist(),
               actions=list(ACTIONS))
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "confusion"}))
    print("confusion (rows true, cols predicted among KTH 6):\n", conf)
    res["sigma"], res["root_sigma"], res["refiner"] = sigma, root_sigma, refiner
    tag = f"_s{sigma:g}_r{root_sigma:g}" + ("_ref" if refiner else "")
    jt = "gemx" if joints.startswith("gemx:") else joints
    json.dump(res, open(os.path.join(root, f"openvocab_bench_{jt}{tag}.json"), "w"), indent=1)


ACTIVITY_PROMPTS = {  # Harmony4D activities, written like the bank's prompts
    "mma": "A person fights in mixed martial arts, throwing punches and kicks at an opponent.",
    "grappling": "A person wrestles and grapples with an opponent on the ground.",
    "ballroom": "A person dances ballroom with a partner, holding them and stepping in rhythm.",
    "sword": "A person fences with a sword, lunging and parrying against an opponent.",
    "hugging": "A person walks up to someone and hugs them.",
}


def bench_pairs(pdir, refiner=None, split="test"):
    """Open-vocabulary activity recognition on real pairs (rdemo.real3d): TMR picks one of the activity prompts for
    the ground-truth, perceived and refined motion of every held-out pair. Activity = sequence name without digits."""
    import glob
    import re
    R = TMRRecogniser()
    names = list(ACTIVITY_PROMPTS)
    with torch.no_grad():
        temb = R.tmr.encode_raw_text([ACTIVITY_PROMPTS[n] for n in names], unit_vector=True).reshape(len(names), -1)
    ref = None
    if refiner:
        from .refiner import load, refine
        ref = load(refiner)

    def pick(j):
        x = torch.from_numpy(to_soma30(j)).float().to(R.dev)[None]
        m = R.tmr.encode_motion(x, original_skeleton=R.sk30, unit_vector=True).reshape(1, -1)
        return names[int((m @ temb.T.to(m.dtype)).argmax())]

    hits = {"gt": 0, "perceived": 0, "refined": 0}
    n, per_act = 0, {}
    for f in sorted(glob.glob(os.path.join(pdir, "*.npz"))):
        z = np.load(f)
        if str(z["split"]) != split:
            continue
        act = re.sub(r"\d+$", "", os.path.basename(f).split("__")[0].split("_", 1)[1])
        if act not in ACTIVITY_PROMPTS:
            continue
        cp = skel.canonicalize([z["per"]])[0]
        cg = skel.canonicalize([z["gt"]])[0]
        out = {"gt": pick(cg), "perceived": pick(cp)}
        if ref is not None:
            out["refined"] = pick(refine(ref, cp))
        for k, v in out.items():
            hits[k] += v == act
        per_act.setdefault(act, []).append(out)
        n += 1
    res = {k: round(100 * v / n, 1) for k, v in hits.items() if k in ("gt", "perceived") or ref is not None}
    res["n"], res["chance"] = n, round(100 / len(names), 1)
    res["per_activity_n"] = {a: len(v) for a, v in per_act.items()}
    print(json.dumps(res))
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("embed")
    b = sub.add_parser("bench-pairs")
    b.add_argument("pdir")
    b.add_argument("--refiner", default=None)
    a = sub.add_parser("bench")
    a.add_argument("root")
    a.add_argument("--max", type=int, default=400)
    a.add_argument("--joints", default="extras")
    a.add_argument("--sigma", type=float, default=0.0)
    a.add_argument("--root-sigma", type=float, default=0.0)
    a.add_argument("--refiner", default=None, help="rdemo.refiner checkpoint applied to the canonical joints first")
    x = ap.parse_args()
    if x.cmd == "embed":
        embed()
    elif x.cmd == "bench-pairs":
        bench_pairs(x.pdir, x.refiner)
    else:
        bench(x.root, x.max, x.joints, x.sigma, x.root_sigma, x.refiner)


if __name__ == "__main__":
    main()
