"""One video in -> every method's output, frame-synced (rdemo.showcase.methods).

    python -m rdemo.showcase.process <video.mp4> <out_dir> [--seconds 12]
    python -m rdemo.showcase.process --samples <samples_dir> <out_root>    every clip in samples_dir/manifest.json

Writes out_dir/{raw,motion,bdq,pose2d,pose2d_s,canon2d,stick3d,kimodo}.mp4 (same size, 25 fps, same length), poster.jpg and
meta.json (duration, size, recognised action per 4 s window and person, timings). Run through
rdemo/demo/run_local.sh (laptop) or ~/percep/venv311 (GPU VM), cwd research/privacy-obfuscation.
"""

import argparse
import json
import os
import time

import numpy as np

from ..demo.pipeline import FPS, WIN, Obfuscator, read_video, write_video
from . import methods as M

_ob = None


def obfuscator():
    global _ob
    if _ob is None:
        _ob = Obfuscator()
    return _ob


def process(video, out, seconds=12.0, progress=None, extra=None):
    """-> meta dict. progress(fraction 0-1, stage text) for the UI."""
    os.makedirs(out, exist_ok=True)
    say = progress or (lambda f, s: None)
    t0 = time.time()
    say(0.02, "Reading video")
    frames, src_fps = read_video(video, max_seconds=seconds)
    T, H, W = frames.shape[:3]
    say(0.05, "Loading models" if _ob is None else "Finding people")
    ob = obfuscator()
    n_win = (T + WIN - 1) // WIN

    def on_window(done, total, stage):
        say(0.05 + 0.85 * done / max(total, 1), f"Window {min(done + 1, total)} of {total}: {stage}")

    t1 = time.time()
    real, rel, windows = ob(frames, out_hw=(H, W), progress=on_window)
    t_pipe = time.time() - t1
    say(0.92, "Drawing the other methods")
    per_frame = M.people_per_frame(ob.last_kp2d, T, WIN)
    smooth = M.people_per_frame(ob.last_kp2d, T, WIN, smooth=2.0)
    panels = dict(raw=frames, motion=M.motion_map(frames), bdq=M.bdq_vis(frames), pose2d=M.pose2d(per_frame, H, W),
                  pose2d_s=M.pose2d(smooth, H, W), canon2d=M.canon2d(per_frame, H, W), stick3d=real, kimodo=rel)
    say(0.95, "Encoding")
    for k, v in panels.items():
        write_video(os.path.join(out, f"{k}.mp4"), v)
    from PIL import Image
    Image.fromarray(frames[min(T - 1, int(T * 0.4))]).save(os.path.join(out, "poster.jpg"), quality=85)
    acts = [[p["action"] for p in w["people"]] for w in windows]
    meta = dict(seconds=T / FPS, size=[int(H), int(W)], src_fps=src_fps, windows=windows, actions=acts,
                people=max((len(a) for a in acts), default=0), process_s=round(time.time() - t0, 1),
                pipeline_s=round(t_pipe, 1), realtime_factor=round((T / FPS) / max(time.time() - t0, 1e-6), 2),
                n_windows=n_win, open_vocab=os.environ.get("RDEMO_OPEN") == "1", max_people=ob.max_people, **(extra or {}))
    # the view-free 3D joints per window and person (for checking the recogniser offline; small)
    np.savez_compressed(os.path.join(out, "canon.npz"),
                        **{f"w{w}_p{i}": c for w, cs in enumerate(ob.last_canon) for i, c in enumerate(cs)})
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    say(1.0, "Done")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", nargs="?")
    ap.add_argument("out")
    ap.add_argument("--samples", default=None)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.samples:
        man = json.load(open(os.path.join(a.samples, "manifest.json")))
        for s in man["samples"]:
            dst = os.path.join(a.out, s["id"])
            if os.path.exists(os.path.join(dst, "meta.json")) and not a.force:
                print(f"{s['id']}: done", flush=True)
                continue
            meta = process(os.path.join(a.samples, s["file"]), dst, a.seconds, extra=dict(sample=s))
            print(f"{s['id']}: {meta['seconds']:.1f}s in {meta['process_s']:.0f}s, actions {meta['actions']}", flush=True)
    else:
        meta = process(a.inp, a.out, a.seconds)
        print(f"{meta['seconds']:.1f}s in {meta['process_s']:.0f}s ({meta['realtime_factor']}x), actions {meta['actions']}")


if __name__ == "__main__":
    main()
