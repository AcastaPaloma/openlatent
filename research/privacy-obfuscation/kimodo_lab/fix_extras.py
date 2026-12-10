"""Recompute the skeleton extras (j2d_true, j2d_canon, j2d_canon_hips) of already-rendered datasets without
re-rasterising: re-skin + camera path + projection, ~0.2 s/clip. Frames and masks are untouched.

    python -m kimodo_lab.fix_extras <gen_out> <datasets_root> [--variants full,...] [--prefix kimodo] [--workers 26]
"""

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

from . import build as Bd


def _fix(args):
    from . import body as B
    from . import render as Rn
    from .personas import Persona
    motion_path, pdict, nz, ex_path = args
    old = dict(np.load(ex_path))
    if int(old.get("canon_v", 1)) >= 2:
        return 0
    b, p = Bd._BODY, Persona(**pdict)
    m = B.load_motion(motion_path)
    loc, root = B.orient(m["local"], m["root"], b, nz["heading"])
    loc = b.apply_habit(loc, root, p.habit)
    loc, root = b.retime(loc, root, m["fps"], Bd.FPS, Bd.SECONDS, p.habit["tempo"])
    v, j = b.skin(loc, root, p)
    jc, jh, vc = Bd.canonical_joints(b, loc, root, p, j)
    cam = Rn.Camera(distance=nz["distance"], azimuth_deg=nz["azimuth"],
                    elevation_deg=nz.get("elevation_override", nz["elevation"]), height=nz.get("cam_height", 1.0))
    cams, f = Rn.camera_path(v, cam, v.mean(1))
    jt = Rn.project_path(j, cams, f, cam)
    err = float(np.abs(jt - old["j2d_true"]).max())
    assert err < 0.05, f"{ex_path}: recomputed true joints differ from the rendered ones by {err:.3f} px"
    tmp = ex_path + ".tmp.npz"
    np.savez_compressed(tmp, mask=old["mask"], j2d_true=jt,
                        j2d_canon=Rn.project_path(jc, *Rn.camera_path(vc, cam, vc.mean(1)), cam),
                        j2d_canon_hips=Rn.project_path(jh, cams, f, cam), canon_v=np.int8(2))
    os.replace(tmp, ex_path)
    return 1


def main():
    from .personas import Persona
    ap = argparse.ArgumentParser()
    ap.add_argument("gen")
    ap.add_argument("datasets")
    ap.add_argument("--variants", default=",".join(Bd.VARIANTS))
    ap.add_argument("--prefix", default="kimodo")
    ap.add_argument("--workers", type=int, default=26)
    a = ap.parse_args()
    with Pool(a.workers, initializer=Bd._init) as pool:
        for v in a.variants.split(","):
            root = os.path.join(a.datasets, f"{a.prefix}_{v}")
            kind, _ = Bd.VARIANTS[v]
            people = {d["pid"]: d for d in json.load(open(os.path.join(root, "personas.json")))}
            spec = json.load(open(os.path.join(root, "dataset.json")))
            jobs = []
            for it in spec["items"]:
                pid, action, take = it["id"][1:3], it["id"].split("_")[1], it["id"].rsplit("_t", 1)[1]
                mp = os.path.join(a.gen, "motions", kind, f"{pid}_{action}_{take}.npz")
                jobs.append((mp, people[int(pid)], Bd.nuisance(f"{v}:{it['id']}", action),
                             os.path.join(root, it["frames"].replace("frames/", "extras/").replace(".npy", ".npz"))))
            n = sum(pool.imap_unordered(_fix, jobs, chunksize=4))
            print(f"{a.prefix}_{v}: {n} extras updated", flush=True)


if __name__ == "__main__":
    main()
