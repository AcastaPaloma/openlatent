"""Real footage with 3D ground truth -> refiner training pairs (perceived joints vs motion capture), so the refiner
learns REAL perception errors (the synthetic-only refiner left a synthetic-to-real gap: TMR 31.5% on KTH).

    python3 -m rdemo.real3d h4d-extract <harmony4d_dir>                         stream frames.json -> gt/<seq>.npz
    python -m rdemo.real3d h4d-pairs <harmony4d_dir> <out_dir> --shard 0/4      (~/percep/venv311, GPU)

Harmony4D (Voxel51 mirror; 39 sequences, 2 people in close contact, 20 exo GoPros 4K, 3D COCO-17 per subject at 20 fps,
licence not specified by the authors). Subjects are 'aria01'/'aria02' inside a sequence (not linked across sequences),
so this is training data for the refiner, not an identity benchmark.

Pairs: per sequence, cameras cam01, cam04, ... (every 3rd, 7 views), the whole video decoded once at 25 fps / short
side 240, cut into 4 s windows; each window perceived (rdemo.perceive, fused gravity, focal estimated, as on any
upload); ground truth mapped COCO-17 -> H36M-17, levelled (floor plane fitted to the ankles), interpolated to the
window's 25 fps times; perceived tracks matched to subjects by projecting the ground-truth pelvis into the camera.
Writes <out>/<seq>__<cam>__w<k>__<subject>.npz {per (T,17,3), gt (T,17,3)}; sequences split ~25% test by hash.
"""

import argparse
import hashlib
import json
import os
import time

import numpy as np

COCO = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle']


def coco_to_h36m(c):
    """(...,17,3) COCO -> (...,17,3) H36M (rdemo.skel order)."""
    i = {n: k for k, n in enumerate(COCO)}
    L = lambda n: c[..., i[n], :]  # noqa: E731
    pel = (L('left_hip') + L('right_hip')) / 2
    tho = (L('left_shoulder') + L('right_shoulder')) / 2
    up = tho - pel
    up = up / (np.linalg.norm(up, axis=-1, keepdims=True) + 1e-9)
    head = (L('left_ear') + L('right_ear')) / 2 + up * 0.10
    out = [pel, L('right_hip'), L('right_knee'), L('right_ankle'), L('left_hip'), L('left_knee'), L('left_ankle'),
           (pel + tho) / 2, tho, L('nose'), head, L('left_shoulder'), L('left_elbow'), L('left_wrist'),
           L('right_shoulder'), L('right_elbow'), L('right_wrist')]
    return np.stack(out, -2).astype(np.float32)


def level(j_all):
    """Rotation making world y the up direction: plane fitted to the lowest ankle points, normal oriented to the head.
    j_all (N,17,3) H36M -> (R (3,3), floor height after rotation)."""
    ank = np.concatenate([j_all[:, 3], j_all[:, 6]])
    c = ank.mean(0)
    _, _, vt = np.linalg.svd(ank - c, full_matrices=False)
    n = vt[2]
    if np.dot((j_all[:, 10] - j_all[:, 0]).mean(0), n) < 0:
        n = -n
    # rotation taking n to +y
    y = np.array([0, 1.0, 0])
    v, s, cth = np.cross(n, y), None, float(np.dot(n, y))
    s = np.linalg.norm(v)
    if s < 1e-8:
        R = np.eye(3)
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - cth) / s ** 2)
    floor = float(np.percentile((ank @ R.T)[:, 1], 2))
    return R.astype(np.float32), floor


def h4d_extract(hdir):
    import ijson
    samples = json.load(open(os.path.join(hdir, "samples.json")))["samples"]
    want = {s["_id"]["$oid"]: s["sequence_name"] for s in samples if s.get("camera_name") == "cam01"}
    exo = {s["_id"]["$oid"]: (s["sequence_name"], s["camera_name"]) for s in samples if s.get("camera_type") == "exo"}
    out = os.path.join(hdir, "gt")
    os.makedirs(out, exist_ok=True)
    per, pel2d = {}, {}
    t0 = time.time()
    with open(os.path.join(hdir, "frames.json"), "rb") as f:
        for n, fr in enumerate(ijson.items(f, "frames.item")):
            sid = fr["_sample_id"]["$oid"]
            if sid in exo and fr.get("keypoints"):
                d2 = pel2d.setdefault(exo[sid], {})
                for kp in fr["keypoints"]["keypoints"]:
                    p0 = kp["points"][0]
                    if p0 and p0[0] is not None:
                        d2.setdefault(kp["label"], {})[int(fr["frame_number"])] = (float(p0[0]), float(p0[1]))
            seq = want.get(sid)
            if seq is None or not fr.get("poses3d"):
                continue
            d = per.setdefault(seq, {})
            for p in fr["poses3d"]:
                d.setdefault(p["subject"], {})[int(fr["frame_number"])] = np.array([[float(v) for v in k[:3]] for k in p["keypoints"]], np.float32)
            if n % 200000 == 0:
                print(f"{n} frame records ({time.time() - t0:.0f}s), {len(per)} sequences", flush=True)
    for seq, d in per.items():
        subs = sorted(d)
        frames = sorted(set.intersection(*[set(d[s]) for s in subs]))
        J = np.stack([np.stack([d[s][k] for k in frames]) for s in subs])  # (S,F,17,3) COCO world
        np.savez_compressed(os.path.join(out, f"{seq}.npz"), subjects=np.array(subs), frames=np.array(frames), coco=J)
        print(f"{seq}: {len(subs)} subjects, {len(frames)} frames", flush=True)
    for (seq, cam), d in pel2d.items():  # Harmony4D's own 2D projections: the 3D world is not the COLMAP frame
        subs = sorted(d)
        frames = sorted(set.union(*[set(d[s_]) for s_ in subs]))
        xy = np.full((len(subs), len(frames), 2), np.nan, np.float32)
        for i, s_ in enumerate(subs):
            for j, f_ in enumerate(frames):
                if f_ in d[s_]:
                    xy[i, j] = d[s_][f_]
        np.savez_compressed(os.path.join(out, f"{seq}__{cam}__pel2d.npz"), subjects=np.array(subs), frames=np.array(frames), xy=xy)
    print(f"2D pelvis tracks for {len(pel2d)} camera views", flush=True)


def _project(P, cam, scale):
    """world (N,3) -> pixels (N,2) in the resized frame (pinhole; distortion ignored, fine for matching)."""
    R, t = np.array(cam["camera_extrinsics"]["R"]), np.array(cam["camera_extrinsics"]["t"])
    K = cam["camera_intrinsics"]
    q = P @ R.T + t
    return np.stack([K["fx"] * q[:, 0] / q[:, 2] + K["cx"], K["fy"] * q[:, 1] / q[:, 2] + K["cy"]], 1) * scale


def h4d_pairs(hdir, out, shard="0/1", cam_step=3, win=100, max_windows=8):
    from scipy.optimize import linear_sum_assignment

    from . import perceive as Pc
    from .demo.pipeline import read_video
    k, n = (int(x) for x in shard.split("/"))
    os.makedirs(out, exist_ok=True)
    samples = json.load(open(os.path.join(hdir, "samples.json")))["samples"]
    seqs = sorted({s["sequence_name"] for s in samples})
    seqs = [s for i, s in enumerate(seqs) if i % n == k]
    P = Pc.Perceiver(depth="b")
    for seq in seqs:
        g = np.load(os.path.join(hdir, "gt", f"{seq}.npz"))
        subs, frames, H36 = list(g["subjects"]), g["frames"], coco_to_h36m(g["coco"])  # (S,F,17,3)
        R, floor = level(H36.reshape(-1, 17, 3))
        Hw = H36 @ R.T
        Hw[..., 1] -= floor
        t_gt = (frames - 1) / 20.0
        split = "test" if int(hashlib.sha256(seq.encode()).hexdigest(), 16) % 4 == 0 else "train"
        cams = sorted([s for s in samples if s["sequence_name"] == seq and s["camera_type"] == "exo"], key=lambda s: s["camera_name"])
        for cam in cams[::cam_step]:
            tag = f"{seq}__{cam['camera_name']}"
            if os.path.exists(os.path.join(out, f"{tag}.done")):
                continue
            try:
                fr, _ = read_video(os.path.join(hdir, cam["filepath"]), max_seconds=t_gt[-1] + 0.5)
            except Exception as e:
                print(f"{tag}: unreadable ({e})", flush=True)
                continue
            scale = fr.shape[1] / cam["camera_intrinsics"]["height"]
            for w in range(min(max_windows, len(fr) // win)):
                tt = (w * win + np.arange(win)) / 25.0
                if tt[0] < t_gt[0] or tt[-1] > t_gt[-1]:
                    continue
                inside = t_gt[(t_gt >= tt[0] - 0.2) & (t_gt <= tt[-1] + 0.2)]
                if len(inside) < 2 or np.diff(inside).max() > 0.2:  # annotation gap inside THIS window
                    continue
                gt = np.stack([np.stack([[np.interp(tt, t_gt, Hw[s, :, j, c]) for c in range(3)] for j in range(17)]).transpose(2, 0, 1)
                               for s in range(len(subs))])  # (S,T,17,3) levelled world
                r = P(fr[w * win:(w + 1) * win])
                if not r["tracks"]:
                    continue
                pf = os.path.join(hdir, "gt", f"{seq}__{cam['camera_name']}__pel2d.npz")
                if not os.path.exists(pf):
                    continue
                q = np.load(pf)
                qs, qf, qxy = list(q["subjects"]), (q["frames"] - 1) / 20.0, q["xy"]
                Hh, Ww = fr.shape[1:3]
                pel = []
                for s_ in subs:
                    if s_ not in qs:
                        pel.append(np.full((win, 2), np.nan))
                        continue
                    a = qxy[qs.index(s_)]
                    ok = np.isfinite(a[:, 0])
                    pel.append(np.stack([np.interp(tt, qf[ok], a[ok, 0]) * Ww, np.interp(tt, qf[ok], a[ok, 1]) * Hh], 1)
                               if ok.sum() > 1 else np.full((win, 2), np.nan))
                cost = np.array([[np.nanmean(np.linalg.norm((tr["kp"][:, 11] + tr["kp"][:, 12]) / 2 - pel[s_], axis=1))
                                  for tr in r["tracks"]] for s_ in range(len(subs))])
                cost = np.where(np.isfinite(cost), cost, 1e9)
                for si, ti in zip(*linear_sum_assignment(cost)):
                    if cost[si, ti] > 0.08 * fr.shape[2]:  # no track near this subject
                        continue
                    np.savez_compressed(os.path.join(out, f"{tag}__w{w}__{subs[si]}.npz"), per=r["people"][ti], gt=gt[si],
                                        split=split, pelvis_px=np.float32(cost[si, ti]))
            open(os.path.join(out, f"{tag}.done"), "w").write("")
            print(f"[{time.strftime('%H:%M:%S')}] {tag}: {len(fr)} frames, split {split}", flush=True)


# ------------------------------------------------------------------------------------------------ CMU Panoptic
# COCO-19 (Panoptic): 0 neck, 1 nose, 2 body centre, 3 lsho, 4 lelb, 5 lwri, 6 lhip, 7 lknee, 8 lank, 9 rsho, 10 relb,
# 11 rwri, 12 rhip, 13 rknee, 14 rank, 15 leye, 16 lear, 17 reye, 18 rear. Centimetres, y pointing DOWN.
def panoptic_to_h36m(c):
    """(...,19,3) Panoptic metres with y up -> (...,17,3) H36M."""
    pel, tho = c[..., 2, :], c[..., 0, :]
    up = tho - pel
    up = up / (np.linalg.norm(up, axis=-1, keepdims=True) + 1e-9)
    head = (c[..., 16, :] + c[..., 18, :]) / 2 + up * 0.10
    out = [pel, c[..., 12, :], c[..., 13, :], c[..., 14, :], c[..., 6, :], c[..., 7, :], c[..., 8, :], (pel + tho) / 2, tho,
           c[..., 1, :], head, c[..., 3, :], c[..., 4, :], c[..., 5, :], c[..., 9, :], c[..., 10, :], c[..., 11, :]]
    return np.stack(out, -2).astype(np.float32)


def panoptic_pairs(pdir, out, shard="0/1", win=100, max_windows=20):
    import glob
    import tarfile

    from scipy.optimize import linear_sum_assignment

    from . import perceive as Pc
    from .demo.pipeline import read_video
    k, n = (int(x) for x in shard.split("/"))
    os.makedirs(out, exist_ok=True)
    seqs = sorted(d for d in os.listdir(pdir) if os.path.isdir(os.path.join(pdir, d, "hdVideos")))
    jobs = [(sq, v) for sq in seqs for v in sorted(glob.glob(os.path.join(pdir, sq, "hdVideos", "hd_*.mp4")))]
    jobs = [j for i, j in enumerate(jobs) if i % n == k]
    P = Pc.Perceiver(depth="b")
    cache = {}
    for sq, vpath in jobs:
        cam = os.path.basename(vpath)[3:-4]  # "00_03"
        tag = f"{sq}__{cam}"
        if os.path.exists(os.path.join(out, f"{tag}.done")):
            continue
        if sq not in cache:
            jdir = os.path.join(pdir, sq, "hdPose3d_stage1_coco19")
            if not os.path.isdir(jdir):
                with tarfile.open(os.path.join(pdir, sq, "hdPose3d_stage1_coco19.tar")) as tf:
                    tf.extractall(os.path.join(pdir, sq))
            bodies = {}
            for f in sorted(glob.glob(os.path.join(jdir, "body3DScene_*.json"))):
                idx = int(os.path.basename(f)[12:20])
                for b in json.load(open(f)).get("bodies", []):
                    j = np.array(b["joints19"], np.float32).reshape(19, 4)
                    bodies.setdefault(int(b["id"]), {})[idx] = j
            calib = {c["name"]: c for c in json.load(open(os.path.join(pdir, sq, f"calibration_{sq}.json")))["cameras"] if c["type"] == "hd"}
            cache = {sq: (bodies, calib)}
        bodies, calib = cache[sq]
        c = calib[cam]
        K, Rc, tc = np.array(c["K"]), np.array(c["R"]), np.array(c["t"]).reshape(3)
        split = "test" if int(hashlib.sha256(sq.encode()).hexdigest(), 16) % 3 == 0 else "train"
        try:
            fr, fps = read_video(vpath, max_seconds=600)
        except Exception as e:
            print(f"{tag}: unreadable ({e})", flush=True)
            continue
        sx, sy = fr.shape[2] / c["resolution"][0], fr.shape[1] / c["resolution"][1]
        nwin = len(fr) // win
        for w in np.linspace(0, nwin - 1, min(max_windows, nwin)).astype(int):
            tt = (w * win + np.arange(win)) / 25.0
            r = None
            gts, pels, ids = [], [], []
            for bid, d in bodies.items():
                idx = np.array(sorted(d))
                tb = idx / 29.97
                if tb[0] > tt[0] or tb[-1] < tt[-1]:
                    continue
                inside = tb[(tb >= tt[0] - 0.2) & (tb <= tt[-1] + 0.2)]
                if np.diff(inside).max() > 0.2:
                    continue
                J = np.stack([d[i][:, :3] for i in idx])  # (F,19,3) cm, y down
                Jt = np.stack([np.stack([np.interp(tt, tb, J[:, jj, cc]) for cc in range(3)], 1) for jj in range(19)], 1)  # (T,19,3)
                q = Jt[:, 2] @ Rc.T + tc
                pels.append(np.stack([(K[0, 0] * q[:, 0] / q[:, 2] + K[0, 2]) * sx, (K[1, 1] * q[:, 1] / q[:, 2] + K[1, 2]) * sy], 1))
                gts.append(panoptic_to_h36m(Jt / 100.0 * np.array([1, -1, 1], np.float32)))
                ids.append(bid)
            if not gts:
                continue
            r = P(fr[w * win:(w + 1) * win])
            if not r["tracks"]:
                continue
            allg = np.concatenate(gts)
            R, floor = level(allg)
            cost = np.array([[np.nanmean(np.linalg.norm((tr["kp"][:, 11] + tr["kp"][:, 12]) / 2 - p_, axis=1)) for tr in r["tracks"]]
                             for p_ in pels])
            for si, ti in zip(*linear_sum_assignment(cost)):
                if cost[si, ti] > 0.08 * fr.shape[2]:
                    continue
                g = gts[si] @ R.T
                g[..., 1] -= floor
                np.savez_compressed(os.path.join(out, f"{tag}__w{w}__b{ids[si]}.npz"), per=r["people"][ti], gt=g.astype(np.float32),
                                    split=split, pelvis_px=np.float32(cost[si, ti]))
        open(os.path.join(out, f"{tag}.done"), "w").write("")
        print(f"[{time.strftime('%H:%M:%S')}] {tag}: {len(fr)} frames, split {split}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["h4d-extract", "h4d-pairs", "panoptic-pairs"])
    ap.add_argument("hdir")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    if a.cmd == "h4d-extract":
        h4d_extract(a.hdir)
    elif a.cmd == "panoptic-pairs":
        panoptic_pairs(a.hdir, a.out, a.shard)
    else:
        h4d_pairs(a.hdir, a.out, a.shard)


if __name__ == "__main__":
    main()
