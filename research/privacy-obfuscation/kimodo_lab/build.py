"""Render generated motions into privharness datasets, one per identity-channel variant.

    full    styled motion, every channel           (what a real recording looks like)
    body    plain motion, body channel only        (shape + bone lengths)
    style   styled motion, style channel only      (Kimodo prompt manner; neutral body, habits and clothes)
    habit   plain motion, habit channel only       (post-hoc kinematic signature)
    look    plain motion, look channel only        (clothing / skin colours)
    none    plain motion, no channel               (control: identity must score at chance)

Per-clip nuisance (facing, camera azimuth/distance, light, backdrop tint) is drawn from a hash of the clip id, so it is
independent of identity. Split: takes < `--test-take` train, the rest test; every persona is in both (closed set, as
in the KTH ilic re-split). Each clip is its own source.

    python -m kimodo_lab.build <gen_out> <datasets_root> [--variants full,body,...] [--workers 24]
"""

import argparse
import hashlib
import json
import os
import time
from multiprocessing import Pool

import numpy as np

VARIANTS = {"full": ("styled", ("body", "style", "habit", "look")), "body": ("plain", ("body",)),
            "style": ("styled", ("style",)), "habit": ("plain", ("habit",)), "look": ("plain", ("look",)),
            "none": ("plain", ())}
LOCOMOTION = ("jogging", "running", "walking")
FPS, SECONDS = 25.0, 4.0


def nuisance(clip_id, action, realism=False, zoom=0.04, tilt=False):
    r = np.random.default_rng(int.from_bytes(hashlib.sha256(f"nuisance:{clip_id}".encode()).digest()[:8], "little"))
    if action in LOCOMOTION:
        heading = float(r.choice([0.0, 180.0]) + r.uniform(-15, 15))
    else:
        heading = float(90.0 + r.uniform(-50, 50))  # roughly facing the camera
    tint = r.uniform(-12, 12, 3)
    real = dict(texture_amp=float(r.uniform(4, 12)), texture_seed=int(r.integers(1 << 30)), noise=float(r.uniform(1.5, 4)),
                jpeg=int(r.integers(40, 81))) if realism else {}
    if tilt:  # camera height 0.6-1.8 m, elevation -5..15 deg (shifts later draws: only for new datasets)
        real.update(cam_height=float(r.uniform(0.6, 1.8)), elevation_override=float(r.uniform(-5, 15)))
    return dict(**real,heading=heading, azimuth=float(r.uniform(-20, 20)), distance=float(4.0 * r.uniform(1 - zoom, 1 + zoom)),
                elevation=float(r.uniform(2, 8)), light=[float(r.uniform(-0.7, 0.7)), 0.8, float(r.uniform(0.2, 0.7))],
                wall=[int(np.clip(205 + tint[i], 0, 255)) for i in range(3)],
                floor=[int(np.clip(148 + tint[i] * 0.8, 0, 255)) for i in range(3)])


_BODY = None


def canonical_joints(b, loc, root, persona, j_true):
    """The same motion on the neutral body.

    canon       neutral body on its own track, feet on the floor; projected by a camera that follows the NEUTRAL body
                (a camera following the true body would pan at the true stride and leak leg length through drift)
    canon_hips  re-anchored at the true hips and projected by the true camera, like ppv's pose_canon, which rebuilds
                the canonical skeleton outward from the observed pelvis and so keeps hip height (leg length)
    Returns (jc, jh, vc): canonical joints, hip-anchored joints, canonical vertices (for the canonical camera)."""
    neutral = persona.only(*[c for c in persona.channels if c != "body"])
    vc, jc = b.skin(loc, root, neutral)
    jh = jc - jc[:, :1] + j_true[:, :1]
    return jc, jh, vc


def _init():
    global _BODY
    import torch
    torch.set_num_threads(1)
    from .body import Body
    _BODY = Body()


def render_one(motion_path, persona, nz, out_path=None, extras_path=None, return_extras=False):
    """Motion file + persona + nuisance -> (T,H,W,3) uint8 (also saved to out_path if given).

    With extras_path/return_extras also: person mask and 2D skeletons of the true body and of the same motion on the
    neutral body (`canon`), for ground-truth silhouette / canonical stick-figure obfuscators."""
    from . import body as B
    from . import render as Rn
    b = _BODY
    m = B.load_motion(motion_path)
    loc, root = B.orient(m["local"], m["root"], b, nz["heading"])
    loc = b.apply_habit(loc, root, persona.habit)
    loc, root = b.retime(loc, root, m["fps"], FPS, SECONDS, persona.habit["tempo"])
    v, j = b.skin(loc, root, persona)
    cam = Rn.Camera(distance=nz["distance"], azimuth_deg=nz["azimuth"],
                    elevation_deg=nz.get("elevation_override", nz["elevation"]), height=nz.get("cam_height", 1.0),
                    light_dir=tuple(nz["light"]), wall=tuple(nz["wall"]), floor=tuple(nz["floor"]),
                    texture_amp=nz.get("texture_amp", 0.0), texture_seed=nz.get("texture_seed", 0))
    want = extras_path is not None or return_extras
    if want:
        jc, jh, vc = canonical_joints(b, loc, root, persona, j)
        ex = Rn.render_clip(v, b.faces, Rn.face_colors(b, persona.look), cam, track=v.mean(1),
                            joints=dict(true=j, canon_hips=jh), extras=True)
        cams_c, f_c = Rn.camera_path(vc, cam, vc.mean(1))
        ex["joints2d"]["canon"] = Rn.project_path(jc, cams_c, f_c, cam)
        frames = ex["frames"]
        if extras_path:
            tmp = extras_path + ".tmp.npz"
            np.savez_compressed(tmp, mask=(ex["mask"] * 255).astype(np.uint8), j2d_true=ex["joints2d"]["true"],
                                j2d_canon=ex["joints2d"]["canon"], j2d_canon_hips=ex["joints2d"]["canon_hips"],
                                canon_v=np.int8(2))
            os.replace(tmp, extras_path)
    else:
        frames = Rn.render_clip(v, b.faces, Rn.face_colors(b, persona.look), cam)
    if nz.get("noise") or nz.get("jpeg"):
        frames = Rn.degrade(frames, nz.get("noise", 0.0), nz.get("jpeg"), seed=nz.get("texture_seed", 0))
        if want:
            ex["frames"] = frames
    if out_path:
        tmp = out_path + ".tmp.npy"
        np.save(tmp, frames)
        os.replace(tmp, out_path)
    return (frames, ex) if return_extras else frames


def _job(args):
    motion_path, pdict, nz, out_path = args
    ex_path = out_path.replace("/frames/", "/extras/").replace(".npy", ".npz")
    if os.path.exists(out_path) and os.path.exists(ex_path):
        return out_path, 0.0
    from .personas import Persona
    t = time.time()
    render_one(motion_path, Persona(**pdict), nz, out_path, extras_path=ex_path)
    return out_path, time.time() - t


def build_variant(gen, root, variant, people, actions, takes, test_takes, pool, log, name=None, realism=False, zoom=0.04,
                  tilt=False):
    from dataclasses import asdict

    from privharness import spec as S
    kind, keep = VARIANTS[variant]
    os.makedirs(os.path.join(root, "frames"), exist_ok=True)
    os.makedirs(os.path.join(root, "extras"), exist_ok=True)
    items, jobs = [], []
    for p in people:
        pv = p.only(*keep)
        for ai, a in enumerate(actions):
            for t in range(takes):
                cid = f"p{p.pid:02d}_{a}_t{t}"
                mpath = os.path.join(gen, "motions", kind, f"{p.pid:02d}_{a}_{t}.npz")
                if not os.path.exists(mpath):
                    continue
                fr = f"frames/{cid}.npy"
                jobs.append((mpath, asdict(pv), nuisance(f"{variant}:{cid}", a, realism, zoom, tilt), os.path.join(root, fr)))
                items.append(dict(id=cid, frames=fr, start=1, end=int(FPS * SECONDS), labels=dict(action=ai, identity=p.pid),
                                  groups=dict(source=cid, take=f"t{t}"), split="test" if t in test_takes else "train"))
    t0, done = time.time(), 0
    for _, dt in pool.imap_unordered(_job, jobs, chunksize=2):
        done += 1
        if done % 100 == 0:
            log(f"{variant}: {done}/{len(jobs)} clips rendered ({time.time() - t0:.0f}s)")
    targets = [S.Target("action", "utility", "multiclass", list(actions)),
               S.Target("identity", "secret", "multiclass", [f"{p.pid:02d}-{p.name}" for p in people])]
    spec = S.Spec(name=name or f"kimodo_{variant}", modality="video", size=[120, 160], channels=3, fps=FPS, targets=targets,
                  groups=["source", "take"], items=items,
                  meta=dict(source="Synthetic: Kimodo-SOMA-RP-v1 motions on SOMA-X bodies (kimodo_lab)",
                            licence="Kimodo weights: NVIDIA Open Model License; SOMA-X: Apache-2.0",
                            variant=variant, channels=list(keep), motion=kind,
                            note="identity is synthetic and known exactly; see kimodo_lab/GOAL.md"))
    warnings = spec.validate()
    spec.save(root)
    json.dump([asdict(p.only(*keep)) for p in people], open(os.path.join(root, "personas.json"), "w"), indent=1)
    log(f"{variant}: {len(items)} items -> {root} {warnings or ''}")


def main():
    from . import personas as P
    from .generate import ACTIONS
    ap = argparse.ArgumentParser()
    ap.add_argument("gen")
    ap.add_argument("out")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--takes", type=int, default=4)
    ap.add_argument("--test-takes", default="3")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--prefix", default="kimodo", help="dataset folders are <prefix>_<variant>")
    ap.add_argument("--realism", action="store_true", help="textured moving background, sensor noise, JPEG")
    ap.add_argument("--zoom", type=float, default=0.04, help="camera distance varies by +-this fraction per clip")
    ap.add_argument("--tilt", action="store_true", help="camera height 0.6-1.8 m and elevation -5..15 deg per clip")
    a = ap.parse_args()
    people = P.load(os.path.join(a.gen, "personas.json"))
    test_takes = {int(x) for x in a.test_takes.split(",")}

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        open(os.path.join(a.out, "build.log"), "a").write(line + "\n")

    os.makedirs(a.out, exist_ok=True)
    with Pool(a.workers, initializer=_init) as pool:
        for v in a.variants.split(","):
            build_variant(a.gen, os.path.join(a.out, f"{a.prefix}_{v}"), v, people, list(ACTIONS), a.takes, test_takes, pool,
                          log, name=f"{a.prefix}_{v}", realism=a.realism, zoom=a.zoom, tilt=a.tilt)


if __name__ == "__main__":
    main()
