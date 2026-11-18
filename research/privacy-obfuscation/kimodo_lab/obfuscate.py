"""Obfuscators for the demo and the demo attackers, on (T,H,W,3) uint8 clips (numpy, CPU).

Fixed families mirror privharness' catalogue (blur, downsample, motion map, stick figures). Synthetic data adds two
ground-truth versions no real pipeline can have: a perfect person silhouette, and a canonical stick figure drawn from
the same motion re-targeted to the neutral body (body proportions removed exactly, everything else kept).
"""

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

# limbs on the SOMA public skeleton (names from body.Body.joint_names)
LIMBS = [("Hips", "Spine1"), ("Spine1", "Spine2"), ("Spine2", "Chest"), ("Chest", "Neck1"), ("Neck1", "Head"),
         ("Head", "HeadEnd"), ("Chest", "LeftShoulder"), ("LeftShoulder", "LeftArm"), ("LeftArm", "LeftForeArm"),
         ("LeftForeArm", "LeftHand"), ("Chest", "RightShoulder"), ("RightShoulder", "RightArm"),
         ("RightArm", "RightForeArm"), ("RightForeArm", "RightHand"), ("Hips", "LeftLeg"), ("LeftLeg", "LeftShin"),
         ("LeftShin", "LeftFoot"), ("LeftFoot", "LeftToeBase"), ("Hips", "RightLeg"), ("RightLeg", "RightShin"),
         ("RightShin", "RightFoot"), ("RightFoot", "RightToeBase")]


def blur(x, sigma=8.0):
    return np.clip(gaussian_filter(x.astype(np.float32), (0, sigma, sigma, 0)), 0, 255).astype(np.uint8)


def pixelate(x, factor=8):
    T, H, W, C = x.shape
    h, w = H // factor, W // factor
    small = x[:, :h * factor, :w * factor].reshape(T, h, factor, w, factor, C).mean((2, 4))
    up = np.repeat(np.repeat(small, factor, 1), factor, 2)
    out = np.zeros_like(x)
    out[:, :h * factor, :w * factor] = up.astype(np.uint8)
    return out


def gray(x):
    g = (x.astype(np.float32) @ np.array([0.299, 0.587, 0.114]))
    return np.repeat(g[..., None], 3, -1).astype(np.uint8)


def motion_map(x, gain=4.0, factor=8):
    g = gray(x)[..., 0].astype(np.float32)
    d = np.abs(np.diff(g, axis=0, prepend=g[:1])) * gain
    d = np.repeat(np.clip(d, 0, 255)[..., None], 3, -1).astype(np.uint8)
    return pixelate(d, factor) if factor > 1 else d


def silhouette(x, mask, fg=(235, 235, 235), bg=(25, 25, 30)):
    m = (mask.astype(np.float32) / 255.0 if mask.dtype == np.uint8 else mask)[..., None]
    out = m * np.array(fg, np.float32) + (1 - m) * np.array(bg, np.float32)
    return out.astype(np.uint8)


def stick(shape, joints2d, names, width=2, color=(255, 255, 255)):
    """Stick figure on black from (T,J,2) pixel joints."""
    T, H, W = shape[:3]
    idx = {n: i for i, n in enumerate(names)}
    pairs = [(idx[a], idx[b]) for a, b in LIMBS if a in idx and b in idx]
    out = np.zeros((T, H, W), np.uint8)
    s = np.linspace(0, 1, 24)
    for t in range(T):
        for a, b in pairs:
            p = joints2d[t, a][None] + (joints2d[t, b] - joints2d[t, a])[None] * s[:, None]
            xs, ys = np.round(p[:, 0]).astype(int), np.round(p[:, 1]).astype(int)
            ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
            out[t, ys[ok], xs[ok]] = 255
    if width > 1:
        out = maximum_filter(out, size=(1, 2 * width - 1, 2 * width - 1))
    return (out[..., None].astype(np.float32) / 255 * np.array(color, np.float32)).astype(np.uint8)


# name -> (label, family, fn(frames, extras, names))
CATALOGUE = {
    "raw": ("Raw footage", "reference", lambda x, e, n: x),
    "blur8": ("Gaussian blur σ8", "blur", lambda x, e, n: blur(x, 8.0)),
    "pixel8": ("Pixelate ×8", "downsample", lambda x, e, n: pixelate(x, 8)),
    "motion8": ("Motion map", "fixed motion map", lambda x, e, n: motion_map(x, 4.0, 8)),
    "silhouette": ("Silhouette (oracle mask)", "person removal", lambda x, e, n: silhouette(x, e["mask"])),
    "stick": ("Stick figure (true body)", "stick figure", lambda x, e, n: stick(x.shape, e["j2d_true"], n)),
    "stick_canon": ("Canonical stick figure", "canonical stick figure", lambda x, e, n: stick(x.shape, e["j2d_canon"], n)),
    "stick_canon_hips": ("Canonical stick, true hips", "canonical stick figure",
                         lambda x, e, n: stick(x.shape, e["j2d_canon_hips"], n)),
}


def apply(name, frames, extras, names):
    return CATALOGUE[name][2](frames, extras, names)
