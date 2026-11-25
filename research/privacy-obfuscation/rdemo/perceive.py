"""Real perception for the view-free stick figure: video -> per-person 3D joints in a gravity-aligned frame.
Runs in ~/percep/venv (rtmlib, torch, depth_pro_2).

    frames -> 2D keypoints of everyone (rtmlib: YOLOX + RTMPose, COCO-17)
           -> tracks (greedy IoU + keypoint matching, short gaps interpolated)
           -> 3D pose per track, camera frame, root-relative (VideoPose3D, 243-frame temporal conv, COCO -> H36M-17)
           -> metric root position and the floor plane from DepthPro2 on keyframes (gravity = floor normal)
           -> world joints, y up                                       -> rdemo.skel.canonicalize / render

Camera coordinates follow the image: x right, y down, z forward. World: x right, y up, z toward the camera.

    python -m rdemo.perceive bench <rd_set_root> [--max 240] [--gravity depth|level|gt]   accuracy vs ground truth
    python -m rdemo.perceive video <in.mp4> <out.npz>                                      one real video
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

CKPT = os.path.expanduser(os.environ.get("RDEMO_VP3D", "~/percep/ckpt/vp3d_coco.bin"))
DEV = os.environ.get("RDEMO_DEVICE") or ("cuda" if torch.cuda.is_available() else
                                         "mps" if torch.backends.mps.is_available() else "cpu")  # mps: Apple GPU


# ------------------------------------------------------------------------------------------------ 2D keypoints
class Pose2D:
    """rtmlib YOLOX + RTMPose. The person detector runs every `det_every` frames (rtmlib.PoseTracker reuses the last
    frame's keypoint boxes in between), which is most of the speed-up; identities are assigned by `track` below."""

    def __init__(self, mode="balanced", det_every=5):
        from rtmlib import Body, PoseTracker
        self.mode, self.det_every = mode, det_every
        self.make = lambda: PoseTracker(Body, det_frequency=det_every, tracking=False, mode=mode, backend="onnxruntime",
                                        device="cuda" if DEV == "cuda" else "cpu")
        self.m = self.make()

    def __call__(self, frames_rgb, score_min=0.3):
        """(T,H,W,3) RGB uint8 -> per frame (kp (N,17,2), sc (N,17)) of people with mean score >= score_min."""
        self.m.reset() if hasattr(self.m, "reset") else None  # a new video: detect on its first frame
        self.m.frame_cnt = 0
        out = []
        for f in frames_rgb:
            kp, sc = self.m(np.ascontiguousarray(f[..., ::-1]))
            kp, sc = np.asarray(kp, np.float32).reshape(-1, 17, 2), np.asarray(sc, np.float32).reshape(-1, 17)
            keep = sc.mean(1) >= score_min
            out.append((kp[keep], sc[keep]))
        return out


def _box(kp):
    return np.array([kp[:, 0].min(), kp[:, 1].min(), kp[:, 0].max(), kp[:, 1].max()], np.float32)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6)


def track(dets, T, max_gap=10, min_cover=0.3):
    """Greedy frame-to-frame association. -> list of dict(kp (T,17,2), sc (T,17)) with gaps <= max_gap linearly
    interpolated and the ends held; tracks seen in < min_cover of frames are dropped (false positives)."""
    from scipy.optimize import linear_sum_assignment
    tracks = []  # dict(kp {t: (17,2)}, sc {t: (17,)}, last t, box)
    for t, (kp, sc) in enumerate(dets):
        live = [k for k, tr in enumerate(tracks) if t - tr["last"] <= max_gap]
        if len(kp) and live:
            cost = np.ones((len(live), len(kp)))
            for i, k in enumerate(live):
                tb = tracks[k]["box"]
                diag = np.hypot(tb[2] - tb[0], tb[3] - tb[1]) + 1e-6
                for j in range(len(kp)):
                    d = np.linalg.norm(kp[j] - tracks[k]["kp"][tracks[k]["last"]], axis=1).mean() / diag
                    cost[i, j] = 1 - _iou(tb, _box(kp[j])) + 0.5 * d
            ri, ci = linear_sum_assignment(cost)
            used = set()
            for i, j in zip(ri, ci):
                if cost[i, j] < 1.2:
                    tr = tracks[live[i]]
                    tr["kp"][t], tr["sc"][t], tr["last"], tr["box"] = kp[j], sc[j], t, _box(kp[j])
                    used.add(j)
            new = [j for j in range(len(kp)) if j not in used]
        else:
            new = list(range(len(kp)))
        for j in new:
            tracks.append(dict(kp={t: kp[j]}, sc={t: sc[j]}, last=t, box=_box(kp[j])))
    out = []
    for tr in tracks:
        ts = np.array(sorted(tr["kp"]))
        if len(ts) < min_cover * T:
            continue
        K = np.stack([tr["kp"][t] for t in ts])
        S = np.stack([tr["sc"][t] for t in ts])
        grid = np.arange(T)
        kp = np.stack([[np.interp(grid, ts, K[:, j, c]) for c in range(2)] for j in range(17)]).transpose(2, 0, 1)
        sc = np.stack([np.interp(grid, ts, S[:, j]) for j in range(17)], 1)
        sc[(grid < ts[0]) | (grid > ts[-1])] *= 0.5  # held ends are less certain
        out.append(dict(kp=kp.astype(np.float32), sc=sc.astype(np.float32), seen=float(len(ts) / T)))
    return out


# ------------------------------------------------------------------------------------------------ 2D -> 3D lifting
class TemporalModel(nn.Module):
    """VideoPose3D (Pavllo et al., CVPR 2019), non-causal, filter widths 3x5 (243 frames); weights CC BY-NC 4.0."""

    def __init__(self, J=17, channels=1024, widths=(3, 3, 3, 3, 3), dropout=0.25):
        super().__init__()
        self.pad = [widths[0] // 2]
        self.expand_conv = nn.Conv1d(J * 2, channels, widths[0], bias=False)
        self.expand_bn = nn.BatchNorm1d(channels, momentum=0.1)
        conv, bn = [], []
        dil = widths[0]
        for w in widths[1:]:
            self.pad.append((w - 1) * dil // 2)
            conv += [nn.Conv1d(channels, channels, w, dilation=dil, bias=False), nn.Conv1d(channels, channels, 1, bias=False)]
            bn += [nn.BatchNorm1d(channels, momentum=0.1), nn.BatchNorm1d(channels, momentum=0.1)]
            dil *= w
        self.layers_conv, self.layers_bn = nn.ModuleList(conv), nn.ModuleList(bn)
        self.shrink = nn.Conv1d(channels, J * 3, 1)
        self.relu, self.drop = nn.ReLU(inplace=True), nn.Dropout(dropout)
        self.J = J

    @property
    def receptive_field(self):
        return 1 + 2 * sum(self.pad)

    def forward(self, x):  # (N, T, J, 2) -> (N, T - rf + 1, J, 3)
        n, t = x.shape[:2]
        x = x.reshape(n, t, -1).permute(0, 2, 1)
        x = self.drop(self.relu(self.expand_bn(self.expand_conv(x))))
        for i in range(len(self.pad) - 1):
            p = self.pad[i + 1]
            res = x[:, :, p:x.shape[2] - p]
            x = self.drop(self.relu(self.layers_bn[2 * i](self.layers_conv[2 * i](x))))
            x = res + self.drop(self.relu(self.layers_bn[2 * i + 1](self.layers_conv[2 * i + 1](x))))
        return self.shrink(x).permute(0, 2, 1).reshape(n, -1, self.J, 3)


class Lifter:
    FLIP_IN = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]  # COCO left/right
    FLIP_OUT = [0, 4, 5, 6, 1, 2, 3, 7, 8, 9, 10, 14, 15, 16, 11, 12, 13]  # H36M left/right

    def __init__(self):
        self.m = TemporalModel().to(DEV).eval()
        sd = torch.load(CKPT, map_location="cpu")
        self.m.load_state_dict(sd["model_pos"])

    @torch.no_grad()
    def __call__(self, kp, W, H):
        """(T,17,2) COCO pixels -> (T,17,3) H36M metres, camera frame, root-relative (test-time flip averaged)."""
        x = kp / W * 2 - np.array([1, H / W], np.float32)
        p = self.m.receptive_field // 2
        x = np.pad(x, ((p, p), (0, 0), (0, 0)), mode="edge")
        xt = torch.from_numpy(x).float().to(DEV)[None]
        xf = xt.clone()
        xf[..., 0] *= -1
        xf = xf[:, :, self.FLIP_IN]
        y = self.m(torch.cat([xt, xf]))
        yf = y[1:].clone()
        yf[..., 0] *= -1
        y = (y[:1] + yf[:, :, self.FLIP_OUT]) / 2
        y = y[0].cpu().numpy()
        return (y - y[:, :1]).astype(np.float32)


# ------------------------------------------------------------------------------------------------ depth, floor, gravity
class Depth:
    """DepthPro2 (Apple, research-only licence): metric depth for a clip of keyframes that attend to each other and
    share one focal length (estimated when not given)."""

    def __init__(self, size="b"):
        import depth_pro_2 as D
        self.model, self.tf = D.create_model_and_transforms(f"depthpro2-{size.lower()}", device=DEV)

    @torch.no_grad()
    def __call__(self, frames_rgb, f_px=None):
        """(K,H,W,3) uint8 RGB -> depth (K,H,W) metres, focal length in pixels."""
        x = torch.stack([self.tf(np.ascontiguousarray(f)) for f in frames_rgb]).to(DEV)
        r = self.model.infer(x, f_px=f_px)
        return r["depth"].float().cpu().numpy(), float(r["focallength_px"])


def backproject(depth, f, mask=None):
    H, W = depth.shape
    ys, xs = np.mgrid[0:H, 0:W] + 0.5
    pts = np.stack([(xs - W / 2) / f * depth, (ys - H / 2) / f * depth, depth], -1)
    return pts[mask] if mask is not None else pts


def floor_plane(depth, f, person_boxes, iters=300, tol=0.04, seed=0):
    """RANSAC plane on background pixels of the lower 60% of the frame whose normal points roughly 'up' in the image
    (-y, within 70 deg). -> (up (3,) unit vector in camera coords, camera height in metres, inlier share)."""
    H, W = depth.shape
    m = np.zeros((H, W), bool)
    m[int(0.4 * H):] = True
    for b in person_boxes:
        x0, y0, x1, y1 = [int(v) for v in b]
        m[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = False
    m &= np.isfinite(depth) & (depth > 0.2) & (depth < 30)
    P = backproject(depth, f, m)
    if len(P) < 200:
        return None
    r = np.random.default_rng(seed)
    P = P[r.choice(len(P), min(len(P), 20000), replace=False)]
    best = (0, None)
    for _ in range(iters):
        a, b, c = P[r.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if n[1] > 0:
            n = -n
        if n[1] > -np.cos(np.deg2rad(70)):  # not floor-like
            continue
        d = -n @ a
        inl = np.abs(P @ n + d) < tol * np.maximum(1, P[:, 2] / 4)
        if inl.sum() > best[0]:
            best = (inl.sum(), (n, d, inl))
    if best[1] is None:
        return None
    n, d, inl = best[1]
    # least-squares refit on inliers
    Q = P[inl]
    c = Q.mean(0)
    w, v = np.linalg.eigh((Q - c).T @ (Q - c))  # 3x3: the plane normal is the smallest-variance direction
    n = v[:, 0] if v[1, 0] < 0 else -v[:, 0]
    d = -n @ c
    return n.astype(np.float32), float(abs(d)), float(inl.mean())


def _depth_at(d, xy, r=1):
    H, W = d.shape
    x, y = int(round(float(xy[0]))), int(round(float(xy[1])))
    patch = d[max(0, y - r):min(H, y + r + 1), max(0, x - r):min(W, x + r + 1)]
    return float(np.nanmedian(patch)) if patch.size else np.nan


def body_up(tracks, rels, depths):
    """World up in camera coords from the people themselves: the mean thorax-minus-ankles direction of the lifted poses
    (2D->3D lifting gets the tilt but often mirrors it toward/away from the camera), with that sign settled by metric
    depth: seen from above the head is nearer than the feet. -> (unit vector or None, n votes for the sign)."""
    if not rels:
        return None, 0
    v = np.mean([(r[:, 8] - (r[:, 3] + r[:, 6]) / 2).mean(0) for r in rels], 0)
    u = v / (np.linalg.norm(v) + 1e-9)
    votes = []
    for tr in tracks:
        for t, d in depths.items():
            dh = _depth_at(d, tr["kp"][t, 0], 2)
            da = np.nanmean([_depth_at(d, tr["kp"][t, 15], 2), _depth_at(d, tr["kp"][t, 16], 2)])
            if np.isfinite(dh) and np.isfinite(da) and abs(dh - da) > 0.05:
                votes.append(np.sign(dh - da))  # head farther than feet -> camera below -> up has +z
    if votes and np.sign(np.sum(votes)) != np.sign(u[2]) and abs(u[2]) > 0.05:
        u[2] = -u[2]
    return u.astype(np.float32), len(votes)


def cam_to_world(up):
    """Rotation whose rows are world x, y (up), z (toward the camera) in camera coords."""
    up = up / np.linalg.norm(up)
    e1 = np.array([1.0, 0, 0]) - up[0] * up
    e1 /= np.linalg.norm(e1)
    e3 = np.cross(e1, up)
    return np.stack([e1, up, e3]).astype(np.float32)


# ------------------------------------------------------------------------------------------------ full pipeline
class Perceiver:
    def __init__(self, depth="b"):
        self.pose2d, self.lifter = Pose2D(), Lifter()
        self.depth = Depth(depth) if depth else None

    def __call__(self, frames, gravity="fused", f_px=None, up_gt=None, every=10):
        """frames (T,H,W,3) RGB -> dict(people [(T,17,3) world], tracks, up, f, timing). f_px None = estimated.

        gravity  fused  body axis of the lifted people (sign from DepthPro2 depth), replaced by the DepthPro2 floor
                        normal when the two agree within 40 deg (default)
                 depth  floor normal from DepthPro2 only (fallback: level camera when no floor is found)
                 body   body axis only
                 level  assume a level camera (what a 2D pipeline implicitly does)
                 gt     `up_gt` given (synthetic oracle, for ablation)"""
        T, H, W = frames.shape[:3]
        if T == 0:
            raise ValueError("Perceiver: empty clip")
        tm = {}
        t0 = time.time()
        tracks = track(self.pose2d(frames), T)
        tm["pose2d"] = time.time() - t0
        t0 = time.time()
        rel = [self.lifter(tr["kp"], W, H) for tr in tracks]
        tm["lift"] = time.time() - t0
        t0 = time.time()
        up, f, depths = np.array([0, -1.0, 0], np.float32), f_px, {}
        if self.depth is not None:
            keys = list(range(0, T, every))
            d, fd = self.depth(frames[keys], f_px=f_px)
            f = f or fd
            depths = dict(zip(keys, d))
            ups = []
            for t in keys:
                fp = floor_plane(depths[t], f, [_box(tr["kp"][t]) for tr in tracks])
                if fp is not None and fp[2] > 0.05:
                    ups.append(fp[0])  # the floor normal, oriented to image-up (-y), is world up in camera coords
            floor_up = None
            if ups:
                u = np.median(np.stack(ups), 0)
                floor_up = (u / np.linalg.norm(u)).astype(np.float32)
            bup, _ = body_up(tracks, rel, depths)
            ang = lambda a, b: float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))  # noqa: E731
            if gravity == "depth" and floor_up is not None:
                up = floor_up
            elif gravity == "body" and bup is not None:
                up = bup
            elif gravity == "fused":
                # the floor plane is precise when it is a real floor; trust it only where the people agree with it
                # (40 deg: real floors agree with lifted bodies within ~25 deg, e.g. KTH grass; the synthetic renders'
                # image-space floor texture gives 50-120 deg; lifted bodies lean with the action, so 20 deg was too tight)
                up = floor_up if (floor_up is not None and bup is not None and ang(floor_up, bup) < 40) else (bup if bup is not None else up)
            tm["floor_vs_body_deg"] = None if floor_up is None or bup is None else ang(floor_up, bup)
        if gravity == "gt" and up_gt is not None:
            up = np.asarray(up_gt, np.float32)
        tm["depth"] = time.time() - t0
        f = f or (H / 2) / np.tan(np.deg2rad(25))
        Rw = cam_to_world(up)
        people = []
        for tr, r in zip(tracks, rel):
            root = self._root(tr, r, depths, f, H, W)
            cam = r + root[:, None]
            people.append((cam @ Rw.T).astype(np.float32))
        return dict(people=people, tracks=tracks, rel=rel, up=up, f=float(f), timing=tm)

    @staticmethod
    def _root(tr, rel, depths, f, H, W):
        """Camera-frame pelvis per frame: 2D pelvis back-projected at a depth from DepthPro2 (median over the torso box
        at keyframes, +0.1 m from surface to pelvis centre, interpolated) or, without depth, from the 2D body height."""
        T = len(tr["kp"])
        pel = (tr["kp"][:, 11] + tr["kp"][:, 12]) / 2
        if depths:
            ts, zs = [], []
            for t, d in depths.items():
                k = tr["kp"][t]
                x0, x1 = int(min(k[[5, 6, 11, 12], 0])), int(max(k[[5, 6, 11, 12], 0])) + 1
                y0, y1 = int(min(k[[5, 6, 11, 12], 1])), int(max(k[[5, 6, 11, 12], 1])) + 1
                patch = d[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
                if patch.size and np.isfinite(patch).any():
                    ts.append(t)
                    zs.append(float(np.nanmedian(patch)) + 0.1)
            z = np.interp(np.arange(T), ts, zs) if ts else None
        else:
            z = None
        if z is None:
            h = np.ptp(rel[:, :, 1], axis=1).mean() + 1e-3  # metres head-to-ankle from the lifted pose
            hp = np.maximum(tr["kp"][:, :, 1].max(1) - tr["kp"][:, :, 1].min(1), 1.0)
            z = f * h / hp
        return np.stack([(pel[:, 0] - W / 2) / f * z, (pel[:, 1] - H / 2) / f * z, z], 1).astype(np.float32)


# ------------------------------------------------------------------------------------------------ accuracy vs ground truth
def gt_up_cam(cam_R):
    """kimodo_lab camera rows (right, up, -forward) in world -> world up (0,1,0) in image camera coords."""
    R = cam_R[0]
    return np.array([R[0, 1], -R[1, 1], -R[2, 1]], np.float32)


def _procrustes_err(a, b):
    """Mean per-joint error after per-frame similarity alignment of a to b, (T,J,3)."""
    errs = []
    for x, y in zip(a, b):
        mx, my = x.mean(0), y.mean(0)
        X, Y = x - mx, y - my
        U, s, Vt = np.linalg.svd(X.T @ Y)
        Rm = U @ Vt
        if np.linalg.det(Rm) < 0:
            U[:, -1] *= -1
            s[-1] *= -1
            Rm = U @ Vt
        sc = s.sum() / (X ** 2).sum()
        errs.append(np.linalg.norm(sc * X @ Rm - Y, axis=1).mean())
    return float(np.mean(errs))


def _yaw_aligned_err(a, b):
    """Root-relative error in the world frame after the single best rotation about the vertical (world yaw is
    arbitrary), (T,J,3): measures tilt and pose errors that canonicalisation cannot undo."""
    A, B = a - a[:, :1], b - b[:, :1]
    best = np.inf
    for th in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        best = min(best, float(np.linalg.norm(A @ R.T - B, axis=-1).mean()))
    return best


def bench(root, n_max=240, gravity="fused", depth_size="b", save=True, known_f=False):
    from . import skel
    spec = json.load(open(os.path.join(root, "dataset.json")))
    items = [it for it in spec["items"] if it["split"] == "test"]
    items = [items[i] for i in np.random.default_rng(0).permutation(len(items))[:n_max]]
    scenes = {j["id"]: j for j in json.load(open(os.path.join(root, "scenes.json")))}
    P = Perceiver(depth=depth_size)  # depth also gives the metric root path under every gravity option
    out_dir = os.path.join(root, f"perceived_{gravity}")  # one folder per gravity option
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for k, it in enumerate(items):
        fr = np.load(os.path.join(root, "src", it["id"] + ".npy"))
        ex = np.load(os.path.join(root, "extras", it["id"] + ".npz"))
        gt = list(ex["joints3d"])
        upg = gt_up_cam(ex["cam_R"])
        t0 = time.time()
        r = P(fr, gravity=gravity, f_px=float(ex["cam_f"]) if known_f else None, up_gt=upg)
        dt = time.time() - t0
        # match tracks to people by 2D pelvis distance
        from scipy.optimize import linear_sum_assignment
        g2 = ex["joints2d"][:, :, 0]  # (P,T,2) pelvis
        cost = np.array([[np.nanmean(np.linalg.norm((tr["kp"][:, 11] + tr["kp"][:, 12]) / 2 - g, axis=1)) for tr in r["tracks"]]
                         for g in g2]) if r["tracks"] else np.zeros((len(gt), 0))
        ri, ci = linear_sum_assignment(cost) if cost.size else ([], [])
        cam = scenes[it["id"]]["cam"]
        ang = float(np.degrees(np.arccos(np.clip(np.dot(r["up"], upg), -1, 1))))
        per = []
        for i, j in zip(ri, ci):
            pa = _procrustes_err(r["rel"][j], _gt_cam(gt[i], ex))
            wy = _yaw_aligned_err(r["people"][j], gt[i])
            cg = skel.canonicalize([gt[i]])[0]
            cp = skel.canonicalize([r["people"][j]])[0]
            per.append(dict(pa_mpjpe=pa, world_mpjpe=wy, canon_mpjpe=float(np.linalg.norm((cp - cp[:, :1]) - (cg - cg[:, :1]), axis=-1).mean()),
                            pelvis_px=float(cost[i, j])))
        rows.append(dict(id=it["id"], n_gt=len(gt), n_tracks=len(r["tracks"]), matched=len(per), elevation=cam["elevation"],
                         azimuth=cam["azimuth"], up_err_deg=ang, seconds=dt, timing=r["timing"], people=per))
        if save:
            np.savez_compressed(os.path.join(out_dir, it["id"] + ".npz"), people=np.stack(r["people"]) if r["people"] else np.zeros((0, len(fr), 17, 3)),
                                up=r["up"], f=r["f"])
        if k % 20 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {k}/{len(items)} {it['id']}: {len(per)}/{len(gt)} people, up err {ang:.1f} deg, "
                  f"{dt:.1f}s", flush=True)
    json.dump(rows, open(os.path.join(root, f"perceive_bench_{gravity}.json"), "w"), indent=1)
    summarize(rows, gravity)


def _gt_cam(j_world, ex):
    """GT world joints -> image camera coords (first frame's camera; pans are horizontal) for the Procrustes metric."""
    R = ex["cam_R"][0]
    eye = ex["cam_eye"][0]
    q = (j_world - eye) @ R.T  # kimodo camera coords: x right, y up, z backward
    return q * np.array([1, -1, -1], np.float32)


def summarize(rows, gravity):
    def band(e):
        return "low (<15)" if e < 15 else "mid (15-35)" if e < 35 else "high (>=35)"
    print(f"\n== perception vs ground truth, gravity={gravity}, {len(rows)} clips")
    for b in ("low (<15)", "mid (15-35)", "high (>=35)", "all"):
        rs = [r for r in rows if b == "all" or band(r["elevation"]) == b]
        ps = [p for r in rs for p in r["people"]]
        if not rs:
            continue
        found = sum(r["matched"] for r in rs) / max(1, sum(r["n_gt"] for r in rs))
        f = lambda k: np.median([p[k] for p in ps]) * 100 if ps else float("nan")  # noqa: E731
        print(f"{b:12s} clips {len(rs):4d}  people found {found:5.1%}  PA-MPJPE {f('pa_mpjpe'):5.1f} cm  world {f('world_mpjpe'):5.1f} cm  "
              f"canonical {f('canon_mpjpe'):5.1f} cm  up err {np.median([r['up_err_deg'] for r in rs]):5.1f} deg  "
              f"{np.median([r['seconds'] for r in rs]):.1f} s/clip")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("bench")
    a.add_argument("root")
    a.add_argument("--max", type=int, default=240)
    a.add_argument("--gravity", default="fused", choices=["fused", "depth", "body", "level", "gt"])
    a.add_argument("--depth-size", default="b")
    a.add_argument("--known-f", action="store_true", help="give the true focal length (default: DepthPro2 estimates it)")
    a = sub.add_parser("video")
    a.add_argument("inp")
    a.add_argument("out")
    x = ap.parse_args()
    if x.cmd == "bench":
        bench(x.root, x.max, x.gravity, x.depth_size, known_f=x.known_f)
    else:
        from .demo_io import read_video
        fr = read_video(x.inp)
        r = Perceiver()(fr)
        np.savez_compressed(x.out, people=np.stack(r["people"]), up=r["up"], f=r["f"])


if __name__ == "__main__":
    main()
