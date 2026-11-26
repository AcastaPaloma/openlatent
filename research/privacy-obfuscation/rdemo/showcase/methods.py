"""The methods the showcase puts side by side, in the order the project found them, with their measured scores.

Scores are MEASURED on real KTH people (25 people, 6 actions, held-out recordings), not on the clip being shown:
    identity  top-1 of the worst attacker retrained on that release (chance 4%); lower is better
    action    top-1 of an action recogniser trained on that release (chance 17%); higher is better
Sources: results/harness/kth_ilic (video + skeleton attackers) for the first four; rdemo/SUMMARY.md (adds the 3D-joint
attacker; the worse of the two is shown) for the 3D stick and Kimodo. The Kimodo row is provisional: the KTH arm shared
one motion across a video's 4 segments (JOURNAL 2026-11-25 06:40).

The fixed filters follow privharness/candidates.py, defined on 120x160 frames, scaled to the showcase's frame height:
    motion   frame difference x4 (ppv.anonymizers 'diff'), then area-downsampled by 32 (at 120 px) and blown back up
    pose2d   COCO stick figure of every tracked person, drawn in the image (candidate 'pose')
    canon2d  the same people redrawn with template bone lengths at half the frame height, anchored at the observed
             mid-hip, then downsampled by 16 at 120 px (candidate 'pose_canon_down16', the harness's top pick on KTH)
2D keypoints come from rtmlib (RTMPose), the perception front end, instead of the harness's Keypoint R-CNN.
"""

import numpy as np

METHODS = [
    dict(key="raw", title="Original", era="Reference", note="What the camera saw.", identity=99.2, action=97.5),
    dict(key="motion", title="Motion map", era="Fixed filters", note="Only what moves, at very low resolution.",
         identity=64.2, action=93.1),
    dict(key="bdq", title="BDQ, visible", era="Fixed filters",
         note="Blur, frame difference, quantise: moving edges only.", identity=None, action=None),
    dict(key="pose2d", title="2D stick figure", era="Skeletons", note="Body keypoints, drawn where the person stood.",
         identity=55.7, action=97.7),
    dict(key="pose2d_s", title="2D stick, smoothed", era="Skeletons",
         note="Same keypoints, interpolated and smoothed over time.", identity=None, action=None),
    dict(key="canon2d", title="Standard stick, pixelated", era="Harness pick",
         note="Standard bone lengths, then pixelated.", identity=13.9, action=88.6),
    dict(key="stick3d", title="View-free 3D stick", era="Robust pipeline",
         note="Lifted to 3D, standard body, fixed camera.", identity=45.4, action=90.3),
    dict(key="kimodo", title="Kimodo re-performance", era="Release",
         note="Only the action and the path survive; a neutral body acts it out.", identity=5.6, action=82.9,
         provisional=True),
]
CHANCE = dict(identity=4.0, action=16.7)

COCO_LIMBS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
              (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6)]
# (parent, child, length as a fraction of the drawing scale); 17 = mid-hip, 18 = mid-shoulder (ppv.anonymizers)
CANON_TREE = [(17, 11, .12), (17, 12, .12), (11, 13, .25), (13, 15, .25), (12, 14, .25), (14, 16, .25), (17, 18, .30),
              (18, 5, .12), (18, 6, .12), (5, 7, .17), (7, 9, .15), (6, 8, .17), (8, 10, .15), (18, 0, .12)]
SCORE_MIN = 0.3


def _cv2():
    import cv2
    return cv2


def _pixelate(img, factor):
    cv2 = _cv2()
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def motion_map(frames):
    """(T,H,W,3) uint8 -> motion map: |frame - previous| x4, pixelated like motion_down32 at 120 px."""
    f = frames.astype(np.float32) / 255.0
    d = np.concatenate([np.zeros_like(f[:1]), np.abs(f[1:] - f[:-1])]) * 4.0
    d = (np.clip(d, 0, 1) * 255).astype(np.uint8)
    factor = max(1, round(32 * frames.shape[1] / 120))
    px = np.stack([_pixelate(x, factor) for x in d]).astype(np.float32)
    # display only: the pixelated difference is faint, so stretch the clip to its 99.5th percentile (a classifier on
    # this release normalises its input; nothing is added)
    top = max(np.percentile(px, 99.5), 1.0)
    return np.clip(px * (255.0 / top), 0, 255).astype(np.uint8)


def bdq_vis(frames, sigma=1.0, gap=2, gain=10.0, levels=9):
    """Fixed BDQ a person can read (harness candidate 'bdq_vis'; sigma in pixels at 120 px): luminance, Gaussian
    blur, difference over `gap` frames x `gain`, quantised to `levels` (odd: an exact zero level), mid-grey = no change."""
    cv2 = _cv2()
    s = sigma * frames.shape[1] / 120
    g = frames.astype(np.float32).mean(-1) / 255.0
    b = np.stack([cv2.GaussianBlur(x, (0, 0), s) for x in g])
    d = np.concatenate([np.zeros_like(b[:gap]), b[gap:] - b[:-gap]]) * gain
    q = np.round((np.clip(d, -1, 1) + 1) / 2 * (levels - 1)) / (levels - 1)
    return np.repeat((q * 255).astype(np.uint8)[..., None], 3, -1)


def people_per_frame(kp2d_windows, T, win=100, smooth=0.0):
    """Pipeline.last_kp2d (per window: [(kp (n,17,2), sc (n,17))]) -> per frame: list of (17,3) (x, y, score).
    smooth > 0: each tracked person's keypoints Gaussian-smoothed over time (sigma in frames), as harness 'pose_smooth'."""
    from scipy.ndimage import gaussian_filter1d
    out = [[] for _ in range(T)]
    for w, people in enumerate(kp2d_windows):
        for kp, sc in people:
            if smooth > 0 and len(kp) > 1:
                kp = gaussian_filter1d(kp, smooth, axis=0, mode="nearest")
            for i in range(len(kp)):
                t = w * win + i
                if t < T:
                    out[t].append(np.concatenate([kp[i], sc[i][:, None]], 1))
    return out


def _draw_limbs(canvas, pts, limbs, thick):
    cv2 = _cv2()
    for a, b in limbs:
        if pts[a, 2] > SCORE_MIN and pts[b, 2] > SCORE_MIN:
            cv2.line(canvas, (int(pts[a, 0] * 16), int(pts[a, 1] * 16)), (int(pts[b, 0] * 16), int(pts[b, 1] * 16)),
                     (255, 255, 255), thick, cv2.LINE_AA, 4)


def pose2d(per_frame, H, W):
    thick = max(2, round(3 * H / 240))
    out = np.zeros((len(per_frame), H, W, 3), np.uint8)
    for t, people in enumerate(per_frame):
        for kp in people:
            _draw_limbs(out[t], kp, COCO_LIMBS, thick)
    return out


def _canonical(kp, H):
    """(17,3) -> (19,3): template bone lengths at half the frame height, joint directions kept, mid-hip anchored."""
    ok = kp[:, 2] > SCORE_MIN
    out = np.zeros((19, 3), np.float32)
    if not (ok[11] and ok[12]):
        return out
    src = np.concatenate([kp[:, :2], ((kp[11, :2] + kp[12, :2]) / 2)[None], ((kp[5, :2] + kp[6, :2]) / 2)[None]])
    good = np.concatenate([ok, [ok[11] and ok[12], ok[5] and ok[6]]])
    out[17] = (*src[17], 1.0)
    for a, b, length in CANON_TREE:
        d = src[b] - src[a]
        n = np.linalg.norm(d)
        if good[a] and good[b] and out[a, 2] > 0 and n > 0:
            out[b] = (*(out[a, :2] + d / n * length * 0.5 * H), 1.0)
    return out


def canon2d(per_frame, H, W):
    """Standard stick (pose_canon, scale 0.5) pixelated like pose_canon_down16 at 120 px."""
    thick = max(2, round(3 * H / 240))
    limbs = [(a, b) for a, b, _ in CANON_TREE]
    factor = max(1, round(16 * H / 120))
    out = np.zeros((len(per_frame), H, W, 3), np.uint8)
    for t, people in enumerate(per_frame):
        for kp in people:
            _draw_limbs(out[t], _canonical(kp, H), limbs, thick)
        px = _pixelate(out[t], factor).astype(np.float32)
        # display only: pixelating thin lines leaves faint blobs, so stretch each frame to full brightness (a
        # classifier on this release normalises its input anyway; the information content is unchanged)
        out[t] = (px * (255.0 / px.max())).astype(np.uint8) if px.max() > 0 else 0
    return out
