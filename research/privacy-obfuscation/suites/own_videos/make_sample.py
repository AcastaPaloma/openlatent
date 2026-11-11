"""Synthetic stand-in for your own videos, so the whole path can be tried before filming anything.

    python3 make_sample.py <out_folder> [--people 4] [--takes 2] [--seconds 2]

Writes <person>_<action>_<scene>_<take>.mp4 files: coloured stick figures, where each "person" has their own body
proportions, shirt colour and gait, and each action its own motion (jump, punch, wave, squat). Two scenes differ by
background. Needs numpy and the ffmpeg command. The default 4 people x 4 actions x 2 scenes x 2 takes = 64 clips,
under 2 MB.

This is synthetic data for a smoke test of naming, preflight and ingest. Scores on it say nothing about real footage.
"""

import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

W, H, FPS = 160, 120, 25
ACTIONS = ("jump", "punch", "wave", "squat")
SCENES = {"home": ((196, 204, 198), (125, 106, 88)), "park": ((150, 190, 230), (70, 130, 70))}  # wall/sky, floor
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


def person(i):
    """Body proportions, colours and a gait quirk that make person i recognisable, as a real person would be."""
    r = np.random.default_rng(1000 + i)
    return dict(torso=r.uniform(20, 28), leg=r.uniform(13, 19), arm=r.uniform(11, 16), head=r.uniform(5, 8),
                width=r.uniform(3, 6), shirt=tuple(int(v) for v in r.integers(40, 230, 3)),
                trousers=tuple(int(v) for v in r.integers(20, 120, 3)), x=r.uniform(-12, 12), tempo=r.uniform(.8, 1.25))


def joints(p, action, t):
    """2-D joints at time t (seconds) for one action."""
    ph = 2 * np.pi * p["tempo"] * t
    lift = squat = 0.0
    arm_l = arm_r = (np.pi * .85, np.pi * .85)  # (upper, fore) angles from straight down
    if action == "jump":
        lift = max(0.0, np.sin(ph)) * 14
        arm_l = arm_r = (np.pi * (.15 + .5 * max(0.0, np.sin(ph))),) * 2
    elif action == "punch":
        k = max(0.0, np.sin(ph))
        arm_r = (np.pi * (.5 - .02 * k), np.pi * (.5 - .45 * (1 - k)))
        arm_l = (np.pi * .6, np.pi * .2)
    elif action == "wave":
        arm_r = (np.pi * .85, np.pi * (.75 + .2 * np.sin(2 * ph)))
        arm_l = (np.pi * .08, np.pi * .08)
    elif action == "squat":
        squat = (1 - np.cos(ph)) / 2
        arm_l = arm_r = (np.pi * .5 * squat + .1,) * 2
    bend = .15 + .9 * squat  # thigh angle from vertical; shins stay vertical, feet stay on the floor
    hip = np.array([W / 2 + p["x"], 96 - lift - p["leg"] * (1 + np.cos(bend))])
    neck = hip + [0, -p["torso"]]
    pol = lambda o, n, a, s=1: o + n * np.array([s * np.sin(a), np.cos(a)])  # noqa: E731
    knees = [pol(hip, p["leg"], bend, s) for s in (-1, 1)]
    feet = [k + [0, p["leg"]] for k in knees]
    elbows = [pol(neck, p["arm"], arm_l[0], -1), pol(neck, p["arm"], arm_r[0], 1)]
    hands = [pol(elbows[0], p["arm"], arm_l[1], -1), pol(elbows[1], p["arm"], arm_r[1], 1)]
    return dict(hip=hip, neck=neck, knees=knees, feet=feet, elbows=elbows, hands=hands,
                head=neck + [0, -p["head"] - 1])


def stroke(img, a, b, w, colour):
    d = b - a
    t = np.clip(((XX - a[0]) * d[0] + (YY - a[1]) * d[1]) / max(1e-6, d @ d), 0, 1)
    m = (XX - a[0] - t * d[0]) ** 2 + (YY - a[1] - t * d[1]) ** 2 <= w * w
    img[m] = colour


def frame(p, action, scene, t, noise):
    sky, floor = SCENES[scene]
    img = np.empty((H, W, 3), np.uint8)
    img[:] = sky
    img[96:] = floor
    if scene == "home":
        img[18:58, 14:46] = (233, 241, 246)
    else:
        img[40:96, 126:134] = (95, 70, 45)
        img[24:50, 116:144] = (60, 120, 60)
    j = joints(p, action, t)
    for k, f in zip(j["knees"], j["feet"]):
        stroke(img, j["hip"], k, p["width"] * .8, p["trousers"])
        stroke(img, k, f, p["width"] * .7, p["trousers"])
    stroke(img, j["neck"], j["hip"], p["width"] * 1.4, p["shirt"])
    for e, hnd in zip(j["elbows"], j["hands"]):
        stroke(img, j["neck"], e, p["width"] * .6, p["shirt"])
        stroke(img, e, hnd, p["width"] * .5, (217, 167, 127))
    m = (XX - j["head"][0]) ** 2 + (YY - j["head"][1]) ** 2 <= p["head"] ** 2
    img[m] = (217, 167, 127)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def write(path, frames):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                          "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    p.stdin.write(np.stack(frames).tobytes())
    p.stdin.close()
    if p.wait():
        sys.exit(f"ffmpeg failed on {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--people", type=int, default=4)
    ap.add_argument("--takes", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=2.0)
    a = ap.parse_args()
    if not shutil.which("ffmpeg"):
        sys.exit("make_sample.py needs the ffmpeg command (brew install ffmpeg).")
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    n = 0
    for i in range(a.people):
        p = person(i)
        for action in ACTIONS:
            for scene in SCENES:
                for take in range(1, a.takes + 1):
                    t0 = rng.uniform(0, 1)
                    frames = [frame(p, action, scene, t0 + k / FPS, rng.integers(-4, 5, (H, W, 1)))
                              for k in range(int(a.seconds * FPS))]
                    write(os.path.join(a.out, f"p{i + 1:02d}_{action}_{scene}_t{take}.mp4"), frames)
                    n += 1
    size = sum(os.path.getsize(os.path.join(a.out, f)) for f in os.listdir(a.out)) / 1e6
    print(f"Wrote {n} synthetic clips ({size:.1f} MB) to {a.out}. Synthetic: for a smoke test only.")


if __name__ == "__main__":
    main()
