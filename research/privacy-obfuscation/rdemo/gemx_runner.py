"""NVIDIA GEM-X (NVlabs/gem-x; Apache-2.0 code, NVIDIA Open Model License weights) as our perception, with every
model loaded once. Runs in ~/gemx/.venv (PyTorch 2.10, py-soma-x 0.3.3), PYTHONPATH=privacy-obfuscation.

GEM-X Body Motion: person detection + tracking (YOLOX-X HumanArt), native77 2D keypoints (ViTPose), frozen Body Pose
features, camera rotation (background SIFT homography, or static), temporal SOMA motion in camera and WORLD
coordinates (y up, metres) from monocular video. It follows the PRIMARY person (largest cumulative box); clips up to
60 s; internal timeline 30 fps. This mirrors gem.inference.body_video.build_body_conditions / run_body_video, minus
the per-call model reloading.

    python -m rdemo.gemx_runner bench <rd_set_root> <out_dir> [--items test --max 240] [--camera background|static]
        writes <out_dir>/<id>.npz {soma77 (T30,77,3), h36m (T25,17,3)} for clips with a src/<id>.npy (25 fps RGB)
    python -m rdemo.gemx_runner video <in.mp4> <out.npz> [--camera background]
"""

import argparse
import json
import os
import tempfile
import time
from dataclasses import asdict

import numpy as np
import torch

GEMX = os.path.expanduser("~/gemx")


class GemX:
    def __init__(self, config=os.path.join(GEMX, "weights/body_video_native77.yaml"), device="cuda"):
        from gem.common.detectors import YOLOXONNX
        from gem.common.pose2d import load_native77_detector
        from gem.common.soma.body import SomaFixedGs1BodyAdapter, SomaRuntimeConfig
        from gem.inference import body_video as BV
        from gem.inference.motion import load_predictor
        from gem.pose.api import load_pose_checkpoint
        self.BV, self.device = BV, device
        self.config = BV.load_body_video_config(config)
        c = self.config
        opts = dict(c["detector"])
        opts["device"] = os.environ.get("GEMX_DET_DEVICE", "cuda")  # the release config runs YOLOX-X on CPU: 68 of 103 s
        self.detector = YOLOXONNX(opts.pop("checkpoint"), **opts)
        ob = c["observations"]
        self.kp = load_native77_detector(ob["checkpoint"], release_id=ob["release_id"], device=device, batch_size=ob.get("batch_size", 4))
        self.release = BV.body_release(c)
        self.pose = load_pose_checkpoint(c["pose"]["checkpoint"], self.release, device=device)
        self.predictor = load_predictor(c["motion"]["checkpoint"], c["motion"], stats_path=c["motion"].get("stats"), device=device)
        self.body = SomaFixedGs1BodyAdapter(SomaRuntimeConfig(data_root=os.path.join(GEMX, "assets/soma"), device=device)).to(device)
        self.names = None

    @torch.no_grad()
    def __call__(self, video_path, camera="background", duration=None):
        """-> dict(soma77 (T,77,3) world at 30 fps, names, track coverage, seconds)."""
        from gem.common.detectors import detect_track
        from gem.inference.camera_motion import camera_motion
        from gem.inference.motion import run_motion
        from gem.inference.video import VideoFrames, normalize_video
        from gem.motion.api import MotionConditionSpec
        from gem.motion.frontend.joint_sets import get_observation_schema
        BV, c = self.BV, self.config
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="gemx-") as tmp:
            norm = os.path.join(tmp, "in.mp4")
            normalize_video(video_path, norm, start=0.0, duration=duration)
            with VideoFrames(norm) as frames:
                tm = {}
                tq = time.time()
                intr = BV.motion_intrinsics(frames.width, frames.height, c.get("camera", {}).get("intrinsics"))
                tracks = detect_track(frames, self.detector, **c.get("tracking", {}))
                tm["detect_track"], tq = time.time() - tq, time.time()
                keypoints = self.kp.predict(frames, tracks.boxes_xys)
                tm["keypoints"], tq = time.time() - tq, time.time()
                cam = camera_motion(frames, intr.numpy(), tracks.boxes_xyxy, mode=camera, keypoints=keypoints.numpy(),
                                    **c.get("camera", {}).get("options", {}))
                tm["camera"], tq = time.time() - tq, time.time()
                feats, fver = BV.extract_body_features(frames, tracks.boxes_xys, intr, self.pose,
                                                      batch_size=c["pose"].get("batch_size", 4), device=self.device)
                tm["pose_features"], tq = time.time() - tq, time.time()
                schema = get_observation_schema(MotionConditionSpec(**c["motion"]["condition_spec"]).observation_joint_set)
                spec = MotionConditionSpec(fver, self.kp.release_id, schema.name)
                n = len(frames)
                seq = {"condition_spec": asdict(spec), "length": torch.tensor([n]), "f_imgseq": feats.unsqueeze(0),
                       "kp2d_native77": keypoints.unsqueeze(0), "bbx_xys": torch.from_numpy(tracks.boxes_xys).unsqueeze(0),
                       "K_fullimg": intr.expand(n, 3, 3).unsqueeze(0).clone(), "cam_angvel": cam["cam_angvel"].unsqueeze(0),
                       "frame_times": (torch.arange(n, dtype=torch.float64) / 30).unsqueeze(0), "sampling_fps": 30.0}
        tq = time.time()
        res = run_motion(self.predictor, seq, device=self.device)
        tm["motion"] = time.time() - tq
        p = {k: v.to(self.device) for k, v in res["pred_soma_params_global"].items()}
        J = self.body(**p, return_joints_only=True)["joints"][0].float().cpu().numpy()
        if self.names is None:
            self.names = [str(x) for x in self.body.runtime.public_joint_names][1:]  # joints omit the leading 'Root'
        return dict(soma77=J.astype(np.float32), names=self.names, observed=float(np.mean(tracks.observed_primary)),
                    seconds=time.time() - t0, timing={k: round(v, 1) for k, v in tm.items()})


def soma77_to_h36m25(J, names):
    """(T30,77,3) at 30 fps -> (T25,17,3) H36M at 25 fps."""
    from .skel import from_soma
    h = from_soma(J, names)
    t30 = np.arange(len(h)) / 30.0
    t25 = np.arange(int(len(h) / 30.0 * 25)) / 25.0
    return np.stack([np.stack([np.interp(t25, t30, h[:, j, c]) for c in range(3)], 1) for j in range(17)], 1).astype(np.float32)


def write_mp4(frames, path, fps=25):
    import imageio.v2 as iio
    iio.mimwrite(path, list(frames), fps=fps, codec="libx264", quality=8, macro_block_size=8)


def bench(root, out, items="test", n_max=240, camera="background", ids_from=None):
    os.makedirs(out, exist_ok=True)
    spec = json.load(open(os.path.join(root, "dataset.json")))
    its = [it for it in spec["items"] if items == "all" or it["split"] == items]
    if ids_from:  # same items as an earlier perception run (e.g. perceived_fused/)
        keep = {f[:-4] for f in os.listdir(ids_from) if f.endswith(".npz")}
        its = [it for it in its if it["id"] in keep]
    else:
        its = [its[i] for i in np.random.default_rng(0).permutation(len(its))[:n_max]]
    G = GemX()
    t0, fails = time.time(), 0
    for k, it in enumerate(its):
        dst = os.path.join(out, it["id"] + ".npz")
        if os.path.exists(dst):
            continue
        given = os.path.join(root, "src_mp4", it["id"] + ".mp4")  # pre-encoded clips (copied from another host)
        with tempfile.TemporaryDirectory() as tmp:
            if os.path.exists(given):
                mp4 = given
            else:
                src = os.path.join(root, "src", it["id"] + ".npy")
                fr = np.load(src if os.path.exists(src) else os.path.join(root, it["frames"]))
                mp4 = os.path.join(tmp, "clip.mp4")
                write_mp4(fr, mp4)
            used = camera
            try:
                r = G(mp4, camera=camera)
            except Exception as e:
                # synthetic renders often lack the textured background GEM-X's homography needs (17 of the first 39
                # mv_random clips): retry assuming a static camera, and record that the fallback was used
                if camera != "static" and "background" in str(e).lower():  # "not enough visible background", "Background camera tracking was lost"
                    try:
                        r, used = G(mp4, camera="static"), "static"
                    except Exception as e2:
                        e = e2
                if used == camera:  # no person, or the fallback failed too: record and move on
                    np.savez_compressed(dst, error=str(e)[:200])
                    fails += 1
                    continue
        np.savez_compressed(dst, soma77=r["soma77"], h36m=soma77_to_h36m25(r["soma77"], r["names"]), observed=r["observed"],
                            seconds=r["seconds"], names=np.array(r["names"]), camera=used)
        if k % 20 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {k}/{len(its)} {it['id']}: {r['seconds']:.1f}s ({fails} failed)", flush=True)
    print(f"done: {len(its)} items, {fails} failed, {time.time() - t0:.0f}s", flush=True)


def evaluate(root, gemx_dir, ours="perceived_fused"):
    """GEM-X vs our perception vs ground truth on the same synthetic clips (single-person mv sets), scored as in
    rdemo.perceive.bench: canonical root-relative error, canonical root-path error (both start at the origin facing +z),
    world error after the best yaw, per-frame PA-MPJPE. Grouped by the camera mode GEM-X ended up using."""
    from . import skel
    from .perceive import _procrustes_err, _yaw_aligned_err

    def score(p, g):
        T = min(len(p), len(g))
        p, g = p[:T], g[:T]
        cp, cg = skel.canonicalize([p])[0], skel.canonicalize([g])[0]
        return dict(canon=float(np.linalg.norm((cp - cp[:, :1]) - (cg - cg[:, :1]), axis=-1).mean()),
                    path=float(np.linalg.norm(cp[:, 0, [0, 2]] - cg[:, 0, [0, 2]], axis=-1).mean()),
                    world=_yaw_aligned_err(p, g), pa=_procrustes_err(p, g))

    rows, missing = [], 0
    for f in sorted(os.listdir(gemx_dir)):
        if not f.endswith(".npz"):
            continue
        iid = f[:-4]
        z = np.load(os.path.join(gemx_dir, f))
        if "error" in z:
            rows.append(dict(id=iid, camera="error"))
            continue
        g = np.load(os.path.join(root, "extras", iid + ".npz"))["joints3d"][0]
        o = os.path.join(root, ours, f)
        if not os.path.exists(o):
            missing += 1
            continue
        op = np.load(o)["people"]
        r = dict(id=iid, camera=str(z["camera"]) if "camera" in z else "background", seconds=float(z["seconds"]),
                 gemx=score(z["h36m"], g))
        if len(op):  # our tracker may return several tracks: the best-matching one (slightly favours us)
            r["ours"] = min((score(q, g) for q in op), key=lambda d: d["canon"])
        rows.append(r)
    json.dump(rows, open(os.path.join(root, "gemx_vs_ours.json"), "w"), indent=1)
    print(f"{len(rows)} clips ({missing} without our perception); median cm (path in cm too)")
    for grp in ("background", "static", "all"):
        rs = [r for r in rows if r["camera"] != "error" and (grp == "all" or r["camera"] == grp)]
        if not rs:
            continue
        both = [r for r in rs if "ours" in r]
        m = lambda who, k, rr: 100 * np.median([r[who][k] for r in rr])  # noqa: E731
        print(f"{grp:10s} n={len(rs):3d}  GEM-X canon {m('gemx', 'canon', rs):5.1f} path {m('gemx', 'path', rs):6.1f} "
              f"world {m('gemx', 'world', rs):5.1f} PA {m('gemx', 'pa', rs):5.1f} | ours (n={len(both)}) canon "
              f"{m('ours', 'canon', both):5.1f} path {m('ours', 'path', both):6.1f} world {m('ours', 'world', both):5.1f} "
              f"PA {m('ours', 'pa', both):5.1f} | GEM-X {np.median([r['seconds'] for r in rs]):.1f} s/clip")
    print(f"GEM-X failed: {sum(r['camera'] == 'error' for r in rows)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("bench")
    a.add_argument("root")
    a.add_argument("out")
    a.add_argument("--items", default="test")
    a.add_argument("--max", type=int, default=240)
    a.add_argument("--camera", default="background")
    a.add_argument("--ids-from", default=None)
    e = sub.add_parser("eval")
    e.add_argument("root")
    e.add_argument("gemx_dir")
    e.add_argument("--ours", default="perceived_fused")
    b = sub.add_parser("video")
    b.add_argument("inp")
    b.add_argument("out")
    b.add_argument("--camera", default="background")
    x = ap.parse_args()
    if x.cmd == "bench":
        bench(x.root, x.out, x.items, x.max, x.camera, x.ids_from)
    elif x.cmd == "eval":
        evaluate(x.root, x.gemx_dir, x.ours)
    else:
        r = GemX()(x.inp, camera=x.camera)
        np.savez_compressed(x.out, soma77=r["soma77"], h36m=soma77_to_h36m25(r["soma77"], r["names"]), names=np.array(r["names"]))
        print(f"{len(r['soma77'])} frames in {r['seconds']:.1f}s {r['timing']}")


if __name__ == "__main__":
    main()
