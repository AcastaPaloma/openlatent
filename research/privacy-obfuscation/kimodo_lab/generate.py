"""Generate Kimodo motions for a persona roster (GPU host, ~/klab/venv).

For every (persona, action, take) two motions are generated:
    styled/<pid>_<action>_<take>.npz   prompt = action + the persona's style clause
    plain/<pid>_<action>_<take>.npz    prompt = action only (an independent sample; carries no identity)

Text embeddings are cached in <out>/text/ (float16, one .npy per prompt + index.json) so Kimodo can later run on a
laptop CPU with no Llama: see CachedText.

    python -m kimodo_lab.generate <out> [--people 16] [--takes 4] [--steps 100] [--batch 48]
"""

import argparse
import hashlib
import json
import os
import time

import numpy as np

# KTH's six actions, phrased for Kimodo. KTH handwaving is both arms over the head.
ACTIONS = {
    "boxing": "throws punches in the air like a boxer while standing in place",
    "handclapping": "claps their hands repeatedly while standing in place",
    "handwaving": "waves both arms above their head while standing in place",
    "jogging": "jogs forward at a steady pace",
    "running": "runs forward fast",
    "walking": "walks forward",
}
SECONDS = 4.5  # source length; clips are cut to 4.0 s after the persona's tempo is applied (tempo <= 1.12)


def postprocess_available():
    """Kimodo's foot-skate cleanup needs its compiled motion_correction module (built on the VM, not on the laptop)."""
    try:
        import motion_correction  # noqa: F401
        return True
    except ImportError:
        return False


def _seed(*parts):
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:4], "little")


def _key(text):
    return hashlib.sha256(text.encode()).hexdigest()[:20]


class CachedText:
    """Text encoder wrapper: serve cached embeddings, compute (and store) missing ones with `inner` if given."""

    def __init__(self, folder, inner=None):
        import torch
        self.folder, self.inner = folder, inner
        os.makedirs(folder, exist_ok=True)
        self.index_path = os.path.join(folder, "index.json")
        self.index = json.load(open(self.index_path)) if os.path.exists(self.index_path) else {}
        self.device, self.dtype = "cpu", torch.float

    def to(self, device=None, dtype=None):
        if device is not None:
            self.device = device
        if dtype is not None:
            self.dtype = dtype
        if self.inner is not None and device is not None:
            self.inner.to(device)
        return self

    def has(self, text):
        return _key(text) in self.index

    def _compute(self, texts):
        emb, lens = self.inner(texts)
        emb = emb.float().cpu().numpy()
        for t, e, n in zip(texts, emb, lens):
            k = _key(t)
            np.save(os.path.join(self.folder, f"{k}.npy"), e[:n].astype(np.float16))
            self.index[k] = t
        tmp = self.index_path + ".tmp"
        json.dump(self.index, open(tmp, "w"), indent=0)
        os.replace(tmp, self.index_path)

    def __call__(self, texts):
        import torch
        texts = [texts] if isinstance(texts, str) else list(texts)
        missing = sorted({t for t in texts if not self.has(t)})
        if missing:
            if self.inner is None:
                raise KeyError(f"no cached embedding for {missing[:3]} (and no text encoder loaded)")
            self._compute(missing)
        arrs = [np.load(os.path.join(self.folder, f"{_key(t)}.npy")).astype(np.float32) for t in texts]
        lens = [a.shape[0] for a in arrs]
        out = np.zeros((len(arrs), max(lens), arrs[0].shape[1]), np.float32)
        for i, a in enumerate(arrs):
            out[i, :len(a)] = a
        return torch.from_numpy(out).to(self.device, self.dtype), lens


def load_kimodo(text_folder, device="cuda:0", with_llm=True):
    from kimodo.model.load_model import load_model
    inner = None
    if with_llm:
        from kimodo.model import LLM2VecEncoder
        from kimodo.model.load_model import TEXT_ENCODER_PRESETS
        inner = LLM2VecEncoder(**TEXT_ENCODER_PRESETS["llm2vec"]["kwargs"])
    text = CachedText(text_folder, inner)
    return load_model("Kimodo-SOMA-RP-v1", device=device, text_encoder=text), text


def save_motion(path, out, i, meta):
    from scipy.spatial.transform import Rotation as R
    loc = out["local_rot_mats"][i]
    rv = R.from_matrix(loc.reshape(-1, 3, 3)).as_rotvec().reshape(loc.shape[0], loc.shape[1], 3).astype(np.float32)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, local_rotvec=rv, root_positions=out["root_positions"][i].astype(np.float32),
                        foot_contacts=out["foot_contacts"][i].astype(np.uint8), fps=np.float32(30.0),
                        meta=json.dumps(meta))
    os.replace(tmp, path)


def generate(model, jobs, steps=100, batch=48, log=print):
    """jobs: list of dict(path, prompt, seed). Skips files that exist; batches by equal length."""
    import torch
    todo = [j for j in jobs if not os.path.exists(j["path"])]
    log(f"{len(jobs) - len(todo)} done, {len(todo)} to generate")
    n_frames = int(SECONDS * 30)
    for b in range(0, len(todo), batch):
        chunk = todo[b:b + batch]
        torch.manual_seed(chunk[0]["seed"])
        np.random.seed(chunk[0]["seed"] % (2 ** 32))
        t = time.time()
        out = model([j["prompt"] for j in chunk], n_frames, num_denoising_steps=steps, num_samples=len(chunk),
                    post_processing=True, return_numpy=True)
        for i, j in enumerate(chunk):
            os.makedirs(os.path.dirname(j["path"]), exist_ok=True)
            save_motion(j["path"], out, i, dict(prompt=j["prompt"], seed=j["seed"], batch_seed=chunk[0]["seed"], steps=steps))
        log(f"batch {b // batch + 1}/{(len(todo) + batch - 1) // batch}: {len(chunk)} motions in {time.time() - t:.1f}s")


def roster_jobs(out, people, takes, actions=ACTIONS, plain=True):
    jobs = []
    for p in people:
        for a, phrase in actions.items():
            for t in range(takes):
                kinds = (("styled", p.prompt(phrase)), ("plain", f"A person {phrase}.")) if plain else (("styled", p.prompt(phrase)),)
                for kind, prompt in kinds:
                    jobs.append(dict(path=os.path.join(out, "motions", kind, f"{p.pid:02d}_{a}_{t}.npz"), prompt=prompt,
                                     seed=_seed(kind, p.pid, a, t)))
    return jobs


def main():
    from . import personas as P
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--people", type=int, default=16)
    ap.add_argument("--takes", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--extra", default=None, help="json list of extra prompts to embed (demo prompt bank)")
    ap.add_argument("--strength", default="strong", choices=["strong", "subtle"])
    ap.add_argument("--plain-from", default=None, help="reuse plain motions of another run (identical prompts/seeds)")
    ap.add_argument("--actions", default="kth", choices=["kth", "open"], help="KTH's six actions or open_prompts.OPEN")
    ap.add_argument("--no-plain", action="store_true", help="styled motions only")
    ap.add_argument("--no-llm", action="store_true", help="use only the cached text embeddings in <out>/text (no Llama)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    people = P.roster(a.people, strength=a.strength)
    if a.plain_from:
        os.makedirs(os.path.join(a.out, "motions"), exist_ok=True)
        link = os.path.join(a.out, "motions", "plain")
        if not os.path.exists(link):
            os.symlink(os.path.join(os.path.abspath(a.plain_from), "motions", "plain"), link)
    P.save(os.path.join(a.out, "personas.json"), people)

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        open(os.path.join(a.out, "generate.log"), "a").write(line + "\n")

    model, text = load_kimodo(os.path.join(a.out, "text"), with_llm=not a.no_llm)
    if a.actions == "open":
        from .open_prompts import OPEN
        actions = OPEN
    else:
        actions = ACTIONS
    jobs = roster_jobs(a.out, people, a.takes, actions, plain=not a.no_plain)
    # embed every prompt up front (one LLM pass), so the cache is complete even if generation is interrupted
    prompts = sorted({j["prompt"] for j in jobs} | set(json.load(open(a.extra)) if a.extra else []))
    text(prompts)
    log(f"text cache: {len(text.index)} prompts")
    jobs.sort(key=lambda j: (j["path"].split("/")[-2], j["path"]))
    generate(model, jobs, a.steps, a.batch, log)
    log("all motions generated")


if __name__ == "__main__":
    main()
