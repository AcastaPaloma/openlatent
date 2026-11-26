"""Demo pipeline: one video in, the disguised video out, every intermediate and its timing kept (~/percep/venv311 with
Kimodo installed; GPU).

    video -> 25 fps, short side 240 -> 4 s windows
          -> rdemo.perceive (2D keypoints + tracking, 3D lifting, DepthPro2 gravity)      per window
          -> rdemo.skel.canonicalize per person                                           view-free real motion
          -> rdemo.recognise model (trained on perceived real KTH joints, 6 actions; the synthetic-trained one
             transferred badly: 31.8% vs 92.4% on KTH test) -> action text
          -> Kimodo re-performance along the canonical path on a neutral body             the release
          -> rdemo.skel.render_canonical: one tile per person, white sticks on black

    python -m rdemo.demo.pipeline <in.mp4> <out_dir> [--steps 30]

Writes out_dir/{original,stick_real,release}.mp4 and result.json (per window: people, actions, timings).
Only `release.mp4` is the disguise; `stick_real.mp4` (the person's own motion, view-free) is shown for comparison and
is NOT private (3D-joint attacker: 86.6% identified on synthetic people).
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from .. import perceive as Pc
from .. import skel

FPS, WIN = 25.0, 100
ACTIONS = ["boxing", "handclapping", "handwaving", "jogging", "running", "walking"]


def read_video(path, max_seconds=30.0):
    """-> (T,H,W,3) uint8 RGB at 25 fps, short side 240, both sides multiples of 16; source fps."""
    import av
    from PIL import Image
    c = av.open(path)
    s = c.streams.video[0]
    src_fps = float(s.average_rate or 25.0)
    frames, t_next, size = [], 0.0, None
    for fr in c.decode(s):
        t = float(fr.pts * fr.time_base) if fr.pts is not None else len(frames) / src_fps
        if t + 1e-6 < t_next:
            continue
        t_next += 1.0 / FPS
        img = fr.to_ndarray(format="rgb24")
        if fr.rotation:
            img = np.ascontiguousarray(np.rot90(img, fr.rotation // 90))
        if size is None:
            h, w = img.shape[:2]
            k = 240 / min(h, w)
            size = (int(round(w * k / 16)) * 16, int(round(h * k / 16)) * 16)
        # resize as frames arrive: keeping full-resolution frames needed ~90 GB for a 10 min 1080p video
        frames.append(np.asarray(Image.fromarray(img).resize(size, Image.BILINEAR)))
        if len(frames) >= max_seconds * FPS:
            break
    return np.stack(frames), src_fps


def write_video(path, frames, fps=FPS):
    """(T,H,W,3) uint8 RGB -> H.264 MP4 by piping raw frames into ffmpeg.

    Not imageio: imageio-ffmpeg starts ffmpeg with preexec_fn=os.setpgrp, i.e. Python code between fork() and exec(),
    which deadlocks in the demo server (200+ threads): every upload left a forked child stuck on a futex and the job
    stuck in 'processing' (2026-11-25). Popen without preexec_fn forks and execs in C, which is safe with threads."""
    import shutil
    import subprocess
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
    frames = np.ascontiguousarray(frames)
    h, w = frames.shape[1:3]
    h2, w2 = h - h % 2, w - w % 2
    p = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w2}x{h2}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                          "-movflags", "+faststart", path], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    _, err = p.communicate(np.ascontiguousarray(frames[:, :h2, :w2]).tobytes())
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {err.decode(errors='replace')[-300:]}")


def _fill_gaps(p):
    """(T,17,3) perceived joints with non-finite frames (e.g. no depth at a keyframe) -> linearly filled over time;
    None if a joint is never finite (seen on stock footage: one NaN frame made the recogniser and Kimodo misbehave)."""
    if np.isfinite(p).all():
        return p
    p = p.copy()
    t = np.arange(len(p))
    for j in range(p.shape[1]):
        for c in range(3):
            ok = np.isfinite(p[:, j, c])
            if not ok.any():
                return None
            p[:, j, c] = np.interp(t, t[ok], p[ok, j, c])
    return p


class Recogniser:
    def __init__(self, path):
        from kimodo_lab.traces import _net
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net = _net(ck["cin"], len(ck["actions"])).to(Pc.DEV).eval()
        self.net.load_state_dict(ck["state"])
        self.mu, self.sd, self.actions = ck["mu"], ck["sd"], ck["actions"]

    @torch.no_grad()
    def __call__(self, canon):
        from kimodo_lab.traces import features
        x = torch.from_numpy((features(canon)[None] - self.mu) / self.sd).float().to(Pc.DEV)
        p = sum(self.net(x[:, s:s + 80]).softmax(1) for s in (0, 10, 20))[0] / 3
        return {a: float(v) for a, v in zip(self.actions, p.cpu().numpy())}


class Obfuscator:
    def __init__(self, gen=os.path.expanduser(os.environ.get("RDEMO_GEN", "~/klab/gen")),
                 recogniser=os.path.expanduser(os.environ.get("RDEMO_RECOGNISER", "~/klab/rd/kth/recogniser_kthrec.pt")),
                 steps=int(os.environ.get("RDEMO_STEPS", 15))):
        from kimodo_lab import body as B
        from kimodo_lab import personas as P
        from kimodo_lab.generate import ACTIONS as PHRASES
        from kimodo_lab.generate import load_kimodo
        self.B, self.phrases, self.steps = B, dict(PHRASES), steps
        self.perceiver = Pc.Perceiver(depth="b")
        self.rec = Recogniser(recogniser)
        # RDEMO_OPEN=1: open-vocabulary actions via TMR over the 203-prompt bank (rdemo.openvocab). Experimental: 80% on
        # ground-truth motion but ~30% on perceived motion (JOURNAL 2026-11-24 22:00); the closed 6-action recogniser
        # (92% on real KTH) stays the default.
        self.open = self.refiner = None
        if os.environ.get("RDEMO_OPEN") == "1":
            from ..openvocab import TMRRecogniser
            self.open = TMRRecogniser()
            ref = os.path.expanduser(os.environ.get("RDEMO_REFINER", "~/klab/rd/refiner_real.pt"))  # synthetic + Harmony4D pairs
            if os.path.exists(ref):  # perceived -> clean motion before TMR (recognition only; the released path is unchanged)
                from ..refiner import load
                self.refiner = load(ref)
        self.max_people = int(os.environ.get("RDEMO_MAX_PEOPLE", 0)) or None
        self.kimodo, _ = load_kimodo(os.path.join(gen, "text"), device=os.environ.get("RDEMO_KIMODO_DEVICE", "cpu" if Pc.DEV == "mps" else Pc.DEV),
                                     with_llm=False)  # Kimodo uses float64, which Apple MPS lacks
        self.body = B.Body()
        self.neutral = P.load(os.path.join(gen, "personas.json"))[0].only()

    def reperform_many(self, canons, actions, seed=0):
        """Re-perform every person of a window in ONE Kimodo call (per-sample path constraints), then skin each on
        the neutral body. -> list of canonical (T,17,3)."""
        from kimodo_lab.generate import postprocess_available

        from ..resynth import path30, root_constraints
        # a broken perceived path (NaN, or a depth jump of tens of metres) makes Kimodo return NaN rotations: keep
        # the path finite and within a room-sized box, and if the output is still not finite, drop the constraint
        paths = [np.clip(np.nan_to_num(path30(c)), -15.0, 15.0).astype(np.float32) for c in canons]
        prompts = [a if a.startswith("A person") else f"A person {self.phrases[a]}." for a in actions]
        for constrained in (True, False):
            torch.manual_seed(seed)
            o = self.kimodo(prompts, len(paths[0]),
                            constraint_lst=[root_constraints(self.kimodo, r) for r in paths] if constrained else None,
                            num_denoising_steps=self.steps, num_samples=len(paths), post_processing=postprocess_available(),
                            return_numpy=True)
            if np.isfinite(o["local_rot_mats"]).all() and np.isfinite(o["root_positions"]).all():
                break
        out = []
        for i in range(len(paths)):
            m = dict(local=o["local_rot_mats"][i].astype(np.float32), root=o["root_positions"][i].astype(np.float32), fps=30.0)
            loc_, rt = self.body.retime(m["local"], m["root"], m["fps"], FPS, WIN / FPS, 1.0)
            _, jj = self.body.skin(loc_, rt, self.neutral)
            out.append(skel.canonicalize([skel.from_soma(jj, self.body.joint_names)])[0])
        return out

    def __call__(self, frames, out_hw=(240, 320), progress=None):
        """-> (real stick, release, windows). Also sets self.last_kp2d: per window, the 2D keypoints of every tracked
        person [(kp (n,17,2), sc (n,17))] (used by rdemo.showcase for the 2D stick panels). progress(done, total, stage)
        is called as windows finish."""
        import queue
        import threading
        H, W = out_hw
        T = len(frames)
        real_out, rel_out, windows = [], [], []
        self.last_kp2d, self.last_canon = [], []
        n_win = (T + WIN - 1) // WIN
        # perception of window k+1 runs in a thread while window k is re-performed (2D pose / depth and Kimodo then
        # overlap on the GPU); the queue holds one window, so memory stays bounded
        q = queue.Queue(maxsize=1)

        def produce():
            try:
                for w0 in range(0, T, WIN):
                    win = frames[w0:w0 + WIN]
                    n = len(win)
                    if n < WIN:  # hold the last frame to fill the window; trimmed after rendering
                        win = np.concatenate([win, np.repeat(win[-1:], WIN - n, 0)])
                    t = time.time()
                    r = self.perceiver(win)
                    q.put((w0, n, r, time.time() - t))
            except Exception as e:  # surface in the consumer
                q.put(e)
            q.put(None)

        threading.Thread(target=produce, daemon=True).start()
        while True:
            item = q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            w0, n, r, t_perc = item
            tm = dict(r["timing"])
            tm["perceive"] = t_perc
            kept = [(_fill_gaps(p), tr) for p, tr in zip(r["people"], r["tracks"]) if tr["seen"] > 0.3]
            kept = [(p, tr) for p, tr in kept if p is not None]
            if self.max_people:  # crowds: keep the people seen longest and largest (RDEMO_MAX_PEOPLE; default all)
                kept.sort(key=lambda x: -x[1]["seen"] * float(np.ptp(x[1]["kp"][:, :, 1], axis=1).mean()))
                kept = kept[:self.max_people]
            people = [p for p, _ in kept]
            self.last_kp2d.append([(tr["kp"][:n], tr["sc"][:n]) for _, tr in kept])
            self.last_canon.append([skel.canonicalize([p])[0] for p in people])
            if progress:
                progress(len(windows), n_win, "re-performing" if people else "no one in view")
            info = dict(start_s=w0 / FPS, people=[])
            if not people:
                real = rel = np.zeros((WIN, H, W, 3), np.uint8)
            else:
                t = time.time()
                canon = [skel.canonicalize([p])[0] for p in people]
                probs = [self.rec(c) for c in canon]
                tm["recognise"] = time.time() - t
                t = time.time()
                if self.open is not None:  # the recognised prompt itself is the text Kimodo performs
                    if self.refiner is not None:
                        from ..refiner import refine
                        tops = [self.open(refine(self.refiner, c))[0] for c in canon]
                    else:
                        tops = [self.open(c)[0] for c in canon]
                    acts = [t[1] for t in tops]
                    probs = [{t[1]: t[2]} for t in tops]
                else:
                    acts = [max(pr, key=pr.get) for pr in probs]
                re = self.reperform_many(canon, acts, seed=w0 * 31)
                tm["reperform"] = time.time() - t
                t = time.time()
                real, _ = skel.render_canonical(people, H, W)
                rel, _ = skel.render_canonical(re, H, W)
                tm["render"] = time.time() - t
                info["people"] = [dict(action=max(pr, key=pr.get), probs=pr) for pr in probs]
            info["timing"] = {k: round(v, 3) for k, v in tm.items() if isinstance(v, float)}
            info["seconds_of_video"] = n / FPS
            windows.append(info)
            real_out.append(real[:n])
            rel_out.append(rel[:n])
            if progress:
                progress(len(windows), n_win, "done" if len(windows) == n_win else "perceiving")
        return np.concatenate(real_out), np.concatenate(rel_out), windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=15)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    frames, src_fps = read_video(a.inp)
    t_read = time.time() - t0
    ob = Obfuscator(steps=a.steps)
    t1 = time.time()
    real, rel, windows = ob(frames)
    t_proc = time.time() - t1
    write_video(os.path.join(a.out, "original.mp4"), frames)
    write_video(os.path.join(a.out, "stick_real.mp4"), real)
    write_video(os.path.join(a.out, "release.mp4"), rel)
    res = dict(input=os.path.basename(a.inp), src_fps=src_fps, seconds=len(frames) / FPS, read_s=t_read, process_s=t_proc,
               realtime_factor=(len(frames) / FPS) / t_proc, windows=windows)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    print(f"{res['seconds']:.1f} s of video processed in {t_proc:.1f} s ({res['realtime_factor']:.2f}x real time); "
          f"actions {[[p['action'] for p in w['people']] for w in windows]}")


if __name__ == "__main__":
    main()
