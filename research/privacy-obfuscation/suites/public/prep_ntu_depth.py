"""Convert NTU RGB+D masked depth (16-bit PNG, millimetres) into 8-bit frame folders the harness can decode.

Why: ingest reads frame folders with OpenCV's IMREAD_COLOR, which turns a 16-bit PNG into 8 bits by dropping the
low byte, so a person at 1.5-4.5 m lands on grey levels 5-17 of 255. Here depth is mapped linearly from
[--near, --far] mm to [255, 1] (near is bright), background (0 = masked out) stays 0, and every --every-th frame
is kept. Output: <out>/SsssCcccPpppRrrrAaaa/000001.png, one folder per sample, same names as the input folders.

    python suites/public/prep_ntu_depth.py <nturgb+d_depth_masked> <out> [--every 3] [--near 500 --far 4500]
                                           [--setups 1-17] [--cameras 1,2,3] [--workers 8]

Needs numpy and Pillow (both in the repo's environment). Idempotent: finished folders are skipped. The derived
frames are a local working copy for the harness; the NTU release agreement forbids redistributing them.
"""

import argparse
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

NTU = re.compile(r"S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})")


def convert(job):
    src, dst, every, near, far = job
    done = os.path.join(dst, ".done")
    if os.path.exists(done):
        return dst, "skipped"
    frames = sorted(f for f in os.listdir(src) if f.lower().endswith(".png"))[::every]
    if not frames:
        return dst, "no frames"
    os.makedirs(dst, exist_ok=True)
    for i, f in enumerate(frames, 1):
        d = np.asarray(Image.open(os.path.join(src, f))).astype(np.float32)
        out = np.where(d > 0, 255.0 - 254.0 * np.clip((d - near) / (far - near), 0, 1), 0).astype(np.uint8)
        Image.fromarray(out).save(os.path.join(dst, f"{i:06d}.png"))
    open(done, "w").close()
    return dst, f"{len(frames)} frames"


def int_set(spec):
    if not spec:
        return None
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--every", type=int, default=3, help="keep every n-th frame (3: 30 fps -> 10 fps)")
    ap.add_argument("--near", type=float, default=500.0)
    ap.add_argument("--far", type=float, default=4500.0)
    ap.add_argument("--setups", default=None)
    ap.add_argument("--cameras", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    setups, cameras = int_set(a.setups), int_set(a.cameras)
    jobs = []
    for dirpath, dirnames, _ in os.walk(a.src):
        for d in dirnames:
            m = NTU.fullmatch(d)
            if m and (not setups or int(m[1]) in setups) and (not cameras or int(m[2]) in cameras):
                jobs.append((os.path.join(dirpath, d), os.path.join(a.out, d), a.every, a.near, a.far))
    print(f"{len(jobs)} samples to convert")
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (dst, status) in enumerate(ex.map(convert, jobs, chunksize=8), 1):
            if status == "no frames" or i % 2000 == 0:
                print(f"[{i}/{len(jobs)}] {os.path.basename(dst)}: {status}", flush=True)


if __name__ == "__main__":
    main()
