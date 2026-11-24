"""View-free 3D stick figures: the disguise the robust demo is built on.

Every source of 3D joints (ground truth from the Kimodo renderer, or joints lifted from real video) goes through the
same three steps, so the synthetic upper bound and the real pipeline differ only in their input:

    canonicalize(people)   per person: bones retargeted to one template (removes stature and proportions), stride
                           rescaled to the template leg, feet put on the floor; per scene: one yaw so the group's mean
                           facing is fixed, start centred at the origin (removes where the camera stood)
    render(people, cam)    white sticks on black from a virtual camera fixed relative to that canonical frame
                           (removes background, lighting, clothing, camera height, angle and distance)

Joints use the Human3.6M 17-joint layout (what common 2D->3D lifters output), metres, y up.
"""

import numpy as np

H36M = ["pelvis", "rhip", "rknee", "rankle", "lhip", "lknee", "lankle", "spine", "thorax", "nose", "head",
        "lshoulder", "lelbow", "lwrist", "rshoulder", "relbow", "rwrist"]
# (parent, child, template length in metres), root first: a mid-size adult
TREE = [(0, 1, .12), (1, 2, .44), (2, 3, .42), (0, 4, .12), (4, 5, .44), (5, 6, .42), (0, 7, .24), (7, 8, .25),
        (8, 9, .12), (9, 10, .12), (8, 11, .16), (11, 12, .28), (12, 13, .25), (8, 14, .16), (14, 15, .28), (15, 16, .25)]
LIMBS = [(a, b) for a, b, _ in TREE]
TEMPLATE_LEG = .44 + .42
ANKLE_HEIGHT = .08

# SOMA (Kimodo) joint names -> H36M index. SOMA's *Arm / *Leg joints sit at the shoulder / hip; *Shoulder is the clavicle.
SOMA_TO_H36M = {"Hips": 0, "RightLeg": 1, "RightShin": 2, "RightFoot": 3, "LeftLeg": 4, "LeftShin": 5, "LeftFoot": 6,
                "Spine2": 7, "Neck1": 8, "Head": 9, "HeadEnd": 10, "LeftArm": 11, "LeftForeArm": 12, "LeftHand": 13,
                "RightArm": 14, "RightForeArm": 15, "RightHand": 16}


def from_soma(joints, names):
    """(T, J_soma, 3) -> (T, 17, 3) H36M layout."""
    idx = {n: i for i, n in enumerate(names)}
    out = np.zeros((joints.shape[0], 17, 3), np.float32)
    for n, k in SOMA_TO_H36M.items():
        out[:, k] = joints[:, idx[n]]
    return out


def facing(j):
    """(T,17,3) -> (T,3) unit horizontal facing direction (perpendicular to the hip and shoulder lines)."""
    across = (j[:, 4] - j[:, 1]) + (j[:, 11] - j[:, 14])  # right -> left
    f = np.cross(across, [0.0, 1.0, 0.0])  # left x up = forward for a y-up, right-handed frame
    f[:, 1] = 0
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)


def retarget(j):
    """Template bone lengths along the H36M tree, keeping every bone's direction; root path rescaled by the leg ratio and
    feet put on the floor. (T,17,3) -> (T,17,3)."""
    T = j.shape[0]
    out = np.zeros_like(j, dtype=np.float32)
    leg = np.median(np.linalg.norm(j[:, 2] - j[:, 1], axis=1) + np.linalg.norm(j[:, 3] - j[:, 2], axis=1)
                    + np.linalg.norm(j[:, 5] - j[:, 4], axis=1) + np.linalg.norm(j[:, 6] - j[:, 5], axis=1)) / 2
    s = TEMPLATE_LEG / max(leg, 1e-3)
    root = j[:, 0].astype(np.float32).copy()
    root[:, [0, 2]] = root[0, [0, 2]] + (root[:, [0, 2]] - root[0, [0, 2]]) * s  # stride length scales with leg length
    out[:, 0] = root
    for a, b, length in TREE:
        d = j[:, b] - j[:, a]
        out[:, b] = out[:, a] + d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9) * length
    floor = np.percentile(np.minimum(out[:, 3, 1], out[:, 6, 1]), 5) - ANKLE_HEIGHT
    out[..., 1] -= floor
    return out.reshape(T, 17, 3)


def _rot_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def canonicalize(people):
    """list of (T,17,3) world joints of the people in one scene -> list of canonical (T,17,3).

    The whole scene gets one yaw (mean facing of everyone over the clip -> +z) and one translation (mean start root ->
    origin), so who stands where relative to whom is kept and the camera's position is not."""
    rt = [retarget(j) for j in people]
    f = np.mean([facing(j).mean(0) for j in rt], 0)
    phi = np.arctan2(f[2], f[0])  # heading angle; R_y(theta) maps phi to phi - theta
    R = _rot_y(phi - np.pi / 2)
    start = np.mean([j[0, 0] for j in rt], 0) * np.array([1, 0, 1], np.float32)
    return [((j - start) @ R.T).astype(np.float32) for j in rt]


def camera(people, H, W, azimuth=35.0, elevation=12.0, fov=45.0, margin=1.25):
    """Virtual camera fixed in the canonical frame: per frame (eye, Rcw), focal length in pixels.

    Distance fits the whole group's extent over the clip (so the framing does not depend on who is tall, only on how
    far apart people stand), the camera pans with the group's smoothed centre."""
    allj = np.concatenate(people, 1)  # (T, P*17, 3)
    T = allj.shape[0]
    centre = allj.mean(1)
    k = 15
    pad = np.pad(centre[:, [0, 2]], ((k, k), (0, 0)), mode="edge")
    sm = np.stack([np.convolve(pad[:, i], np.ones(2 * k + 1) / (2 * k + 1), "valid") for i in range(2)], 1)
    spread = np.max(np.linalg.norm((allj - centre[:, None])[..., [0, 2]], axis=-1))
    f = (H / 2) / np.tan(np.deg2rad(fov) / 2)
    dist = max(3.2, margin * (1.0 + spread) * f / (H / 2))
    az, el = np.deg2rad(azimuth), np.deg2rad(elevation)
    off = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)]) * dist
    cams = []
    for t in range(T):
        target = np.array([sm[t, 0], 0.9, sm[t, 1]])
        eye = target + off
        fwd = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(fwd, [0, 1, 0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        cams.append((eye, np.stack([right, up, -fwd])))
    return cams, f


def project(points, cams, f, H, W):
    """(T,J,3) -> (T,J,2) pixels, (T,J) depth."""
    xy, zz = [], []
    for t, (eye, Rcw) in enumerate(cams):
        q = (points[t] - eye) @ Rcw.T
        z = -q[:, 2]
        xy.append(np.stack([f * q[:, 0] / np.maximum(z, 1e-3) + W / 2, -f * q[:, 1] / np.maximum(z, 1e-3) + H / 2], -1))
        zz.append(z)
    return np.stack(xy).astype(np.float32), np.stack(zz).astype(np.float32)


def draw(j2d, H, W, width=None, depth=None):
    """list of (T,17,2) pixel skeletons -> (T,H,W,3) uint8 white sticks on black (antialiased). With `depth` (list of
    (T,17)) nearer people are drawn last so occlusion order is right."""
    try:  # OpenCV's antialiased lines: ~20x faster than supersampled Pillow (the demo's drawing budget)
        import cv2
        return _draw_cv2(cv2, j2d, H, W, width, depth)
    except ImportError:
        pass
    from PIL import Image, ImageDraw
    T = j2d[0].shape[0]
    ss = 3  # draw at 3x and box-filter down: antialiased lines with only Pillow
    width = width or max(1, int(round(H / 80)))
    out = np.zeros((T, H, W), np.uint8)
    for t in range(T):
        im = Image.new("L", (W * ss, H * ss), 0)
        dr = ImageDraw.Draw(im)
        order = range(len(j2d)) if depth is None else np.argsort([-np.mean(d[t]) for d in depth])
        for p in order:
            pts = j2d[p][t] * ss
            if not np.isfinite(pts).all():
                continue
            for a, b in LIMBS:
                dr.line([tuple(pts[a]), tuple(pts[b])], fill=255, width=width * ss)
        out[t] = np.asarray(im, np.float32).reshape(H, ss, W, ss).mean((1, 3)).astype(np.uint8)
    return np.repeat(out[..., None], 3, -1)


def _draw_cv2(cv2, j2d, H, W, width, depth):
    T = j2d[0].shape[0]
    width = width or max(1, int(round(H / 80)))
    out = np.zeros((T, H, W), np.uint8)
    sh = 4
    for t in range(T):
        order = range(len(j2d)) if depth is None else np.argsort([-np.mean(d[t]) for d in depth])
        for p in order:
            pts = j2d[p][t]
            if not np.isfinite(pts).all():
                continue
            q = np.round(pts * (1 << sh)).astype(np.int64)
            for a, b in LIMBS:
                cv2.line(out[t], (int(q[a, 0]), int(q[a, 1])), (int(q[b, 0]), int(q[b, 1])), 255, width, cv2.LINE_AA, sh)
    return np.repeat(out[..., None], 3, -1)


def render_canonical(people, H, W, layout="panels", **cam_kw):
    """World joints of one scene -> (frames (T,H,W,3) uint8, canonical joints list).

    layout  scene   one canonical frame for the group, one camera (keeps who stands where; people get small when
                    someone walks far)
            panels  (default for 2+ people) each person canonicalised on their own and drawn in their own tile, the
                    camera following them; tiles ordered left to right by where people stand in the group's canonical
                    frame, so the order says nothing about who they are"""
    if len(people) == 1 or layout == "scene":
        can = canonicalize(people)
        cams, f = camera(can, H, W, **cam_kw)
        proj = [project(j, cams, f, H, W) for j in can]
        return draw([p[0] for p in proj], H, W, depth=[p[1] for p in proj]), can
    group = canonicalize(people)
    order = np.argsort([j[:, 0, 0].mean() for j in group])
    P = len(people)
    edges = np.linspace(0, W, P + 1).astype(int)
    out = np.zeros((people[0].shape[0], H, W, 3), np.uint8)
    can = []
    for slot, p in enumerate(order):
        w = edges[slot + 1] - edges[slot]
        cp = canonicalize([people[p]])
        cams, f = camera(cp, H, w, **cam_kw)
        out[:, :, edges[slot]:edges[slot + 1]] = draw([project(cp[0], cams, f, H, w)[0]], H, w)
        can.append(cp[0])
    return out, can
