"""Comparison videos: Kimodo re-performance next to the footage it replaces, for judging by eye whether the release
still shows the action (~/percep/venv311: cv2, Kimodo, rdemo.perceive).

Two formats per clip:
    side   original video | view-free stick figure of the real motion | stick figure of the re-performance (the
           release), recognised action written on it; same 100 frames, in sync
    ghost  the original video with the real motion's skeleton (cyan) and the re-performance (orange, semi-transparent)
           drawn on top, aligned to the person

The re-performance lives in the real motion's canonical frame (rdemo.skel.canonicalize: template bones, root
displacement x TEMPLATE_LEG/leg, feet to the floor, one yaw, start at the origin; Kimodo follows that pelvis path).
`uncanon` inverts that per person (yaw, start, floor shift, stride scale), so the ghost stands where the person stood
and walks the same way, then it goes through the original camera:
    synthetic  the renderer's true camera (extras cam_eye, cam_R, cam_f)
    KTH        rdemo.perceive re-run on the clip: world = cam @ Rw.T with Rw = cam_to_world(up), so cam = world @ Rw,
               pinhole with the estimated f at 240x320 (the resolution perception ran at)
The ghost keeps Kimodo's neutral body, so its limb lengths do not match the person's.

Faithfulness per clip (also written to metrics.json):
    path_m      mean ground-plane distance between the re-performed and the real pelvis, metres, world frame
    pose_cm     per-frame Procrustes-aligned joint error (PA-MPJPE) between re-performance and real motion, cm
    and the same pose error between the real motion and another person's real take of the SAME action, and of a
    DIFFERENT action: the scale on which pose_cm reads (two honest performances of one action differ too)

    python -m rdemo.compare_videos synth ~/klab/rd/mv_random ~/klab/rd/mv_random__resynth_pred <out_dir>
    python -m rdemo.compare_videos kth ~/klab/rd/kth ~/klab/rd/kth__resynth_pred_kthrec <out_dir> --ids a,b
"""

import argparse
import json
import os
import subprocess

import numpy as np

from . import skel

FPS, T, S = 25.0, 100, 2  # display scale: panels 480x640 from the 240x320 projection frame
H0, W0 = 240, 320
REAL, GHOST = (70, 210, 255), (255, 140, 30)  # RGB
SYN_ACTIONS = ["walking", "boxing", "handwaving", "running"]


# ---- canonical frame and its inverse -------------------------------------------------------------------------------

def canon_params(real):
    """The transform skel.canonicalize([real]) applies: (stride scale s, floor shift, yaw R, start)."""
    leg = np.median(np.linalg.norm(real[:, 2] - real[:, 1], axis=1) + np.linalg.norm(real[:, 3] - real[:, 2], axis=1)
                    + np.linalg.norm(real[:, 5] - real[:, 4], axis=1) + np.linalg.norm(real[:, 6] - real[:, 5], axis=1)) / 2
    s = skel.TEMPLATE_LEG / max(leg, 1e-3)
    rt = skel.retarget(real)
    floor = float(real[0, 0, 1] - rt[0, 0, 1])  # retarget keeps the root and shifts everything down by `floor`
    f = skel.facing(rt).mean(0)
    R = skel._rot_y(np.arctan2(f[2], f[0]) - np.pi / 2)
    start = rt[0, 0] * np.array([1, 0, 1], np.float32)
    return s, floor, R, start


def uncanon(c, params):
    """Canonical (T,J,3) -> the real motion's world frame: undo yaw and start, the floor shift, and the stride scale
    (the root's ground-plane displacement from the start is divided by s; the body itself is not rescaled)."""
    s, floor, R, start = params
    w = (c @ R + start).astype(np.float32)  # canonical = (rt - start) @ R.T, R orthonormal
    w[..., 1] += floor
    root = w[:, 0, [0, 2]]
    new = start[[0, 2]] + (root - start[[0, 2]]) / s
    w[..., [0, 2]] += (new - root)[:, None]
    return w


# ---- Kimodo re-performance ----------------------------------------------------------------------------------------

class Reperformer:
    def __init__(self, gen=os.path.expanduser("~/klab/gen")):
        from kimodo_lab import body as B
        from kimodo_lab import personas as P
        self.B, self.body = B, B.Body()
        self.neutral = P.load(os.path.join(gen, "personas.json"))[0].only()

    def __call__(self, motion_path):
        """Stored Kimodo motion (in the real motion's canonical frame) -> (T,17,3) on the neutral body, action text."""
        m = self.B.load_motion(motion_path)
        loc, rt = self.body.retime(m["local"], m["root"], m["fps"], FPS, T / FPS, 1.0)
        _, jj = self.body.skin(loc, rt, self.neutral)
        meta = json.loads(str(np.load(motion_path)["meta"]))
        return skel.from_soma(jj, self.body.joint_names), meta


# ---- metrics ------------------------------------------------------------------------------------------------------

def pa_cm(a, b):
    from .perceive import _procrustes_err
    return 100 * _procrustes_err(a, b)


def path_m(a, b):
    return float(np.linalg.norm(a[:, 0, [0, 2]] - b[:, 0, [0, 2]], axis=1).mean())


# ---- drawing ------------------------------------------------------------------------------------------------------

def _cv2():
    import cv2
    return cv2


def up(frames, k):
    return np.repeat(np.repeat(frames, k, 1), k, 2) if k > 1 else frames


def draw_skel(img, pts, color, width, alpha=1.0, joints=True):
    """Antialiased stick figure on an RGB uint8 image in place; alpha < 1 blends it over the image."""
    cv2 = _cv2()
    if not np.isfinite(pts).all():
        return img
    layer = img.copy()
    q = np.round(pts * 16).astype(np.int64)
    for a, b in skel.LIMBS:
        cv2.line(layer, tuple(map(int, q[a])), tuple(map(int, q[b])), color, width, cv2.LINE_AA, 4)
    if joints:
        for p in q:
            cv2.circle(layer, tuple(map(int, p)), width * 16 // 2 + 16, color, -1, cv2.LINE_AA, 4)
    if alpha >= 1:
        img[:] = layer
    else:
        img[:] = (img * (1 - alpha) + layer * alpha).astype(np.uint8)
    return img


def text(img, s, xy, scale=0.55, color=(255, 255, 255), thick=1, outline=True):
    cv2 = _cv2()
    if outline:  # only over video; on the dark bars the outline leaves fringes
        cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def bar(w, lines, h=None, scale=0.5):
    h = h or 12 + 22 * len(lines)
    b = np.full((h, w, 3), 24, np.uint8)
    for i, (s, c) in enumerate(lines):
        text(b, s, (10, 22 + 22 * i), scale, c, outline=False)
    return b


def crop_box(pts2d, k_min=60.0, pad=1.5, smooth=12):
    """Per-frame 4:3 window (projection pixels) that follows everything drawn, one size for the whole clip:
    (T,4) x0, y0, w, h. The size fits the largest per-frame extent; the centre is smoothed so the view glides."""
    T = pts2d.shape[0]
    lo, hi = np.nanmin(pts2d, 1), np.nanmax(pts2d, 1)  # (T,2)
    h = max(np.max(hi[:, 1] - lo[:, 1]) * pad, np.max(hi[:, 0] - lo[:, 0]) * pad * H0 / W0, k_min)
    w = h * W0 / H0
    if h >= H0:
        return np.tile(np.array([0, 0, W0, H0], np.float32), (T, 1))
    c = (lo + hi) / 2
    cp = np.pad(c, ((smooth, smooth), (0, 0)), mode="edge")
    c = np.stack([np.convolve(cp[:, i], np.ones(2 * smooth + 1) / (2 * smooth + 1), "valid") for i in range(2)], 1)
    x0 = np.clip(c[:, 0] - w / 2, 0, W0 - w)
    y0 = np.clip(c[:, 1] - h / 2, 0, H0 - h)
    return np.stack([x0, y0, np.full(T, w), np.full(T, h)], 1).astype(np.float32)


def crop_frames(raw, boxes, k):
    """raw frames (k raw pixels per projection pixel) -> each frame's box resized to the display size (H0*S, W0*S)."""
    cv2 = _cv2()
    out = []
    for f, (x0, y0, w, h) in zip(raw, boxes * k):
        M = np.array([[W0 * S / w, 0, -x0 * W0 * S / w], [0, H0 * S / h, -y0 * H0 * S / h]], np.float32)
        out.append(cv2.warpAffine(f, M, (W0 * S, H0 * S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    return np.stack(out)


def side_by_side(orig, real, reperf, labels):
    """orig (T,h,w,3) at display size; real / reperf world joints -> (T, bar + h, 3w, 3)."""
    Hd, Wd = orig.shape[1:3]
    rs, _ = skel.render_canonical([real], Hd, Wd)
    rp, _ = skel.render_canonical([reperf], Hd, Wd)  # exactly what is released (white sticks), at display size
    out = []
    heads = [bar(Wd, l, h=58) for l in labels]
    for t in range(len(orig)):
        row = np.concatenate([orig[t], rs[t], rp[t]], 1)
        f = np.concatenate([np.concatenate(heads, 1), row], 0)
        text(f, f"{t / FPS:4.2f} s", (3 * Wd - 80, 58 + Hd - 10), 0.45, (200, 200, 200))
        out.append(f)
    return np.stack(out)


def ghost(orig, real2d, ghost2d, lines):
    out = []
    foot = bar(orig.shape[2], lines)
    for t in range(len(orig)):
        im = orig[t].copy()
        draw_skel(im, real2d[t], REAL, 3)
        draw_skel(im, ghost2d[t], GHOST, 5, alpha=0.6)
        out.append(np.concatenate([im, foot], 0))
    return np.stack(out)


def write_mp4(path, frames, fps=FPS):
    h, w = frames.shape[1:3]
    h2, w2 = h - h % 2, w - w % 2
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w2}x{h2}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", path],
                         stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(frames[:, :h2, :w2]).tobytes())
    p.stdin.close()
    assert p.wait() == 0, path


def write_gif(path, frames, every=2, half=True):
    from PIL import Image
    ims = [Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2), Image.LANCZOS) if half else Image.fromarray(f)
           for f in frames[::every]]
    pal = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in ims]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=int(1000 * every / FPS), loop=0, optimize=True)


# ---- the two sources ----------------------------------------------------------------------------------------------

def project_true_cam(world, ex):
    cams = list(zip(ex["cam_eye"].astype(np.float32), ex["cam_R"].astype(np.float32)))
    return skel.project(world, cams, float(ex["cam_f"]), H0, W0)[0]


def project_perceived(world, up_, f):
    from .perceive import cam_to_world
    cam = world @ cam_to_world(up_)
    z = np.maximum(cam[..., 2], 1e-3)
    return np.stack([f * cam[..., 0] / z + W0 / 2, f * cam[..., 1] / z + H0 / 2], -1).astype(np.float32)


def view_of(real, eye):
    """Camera elevation (deg) and its horizontal angle from the person's front (0 = facing the camera, 180 = back)."""
    fac = skel.facing(real).mean(0)
    pel = real[:, 0].mean(0)
    d = eye.mean(0) - pel
    el = np.degrees(np.arctan2(d[1], np.linalg.norm(d[[0, 2]])))
    dh = d * np.array([1, 0, 1])
    ang = np.degrees(np.arccos(np.clip(fac @ dh / (np.linalg.norm(fac) * np.linalg.norm(dh) + 1e-9), -1, 1)))
    return float(el), float(ang)


def pick_synth(root, spec, scenes):
    """Per action, the held-out take with the most non-side-on camera (high, or behind), person fully in frame."""
    picks = {}
    for act in SYN_ACTIONS:
        best = None
        for it in spec["items"]:
            sc = scenes[it["id"]]
            if it["split"] != "test" or len(sc["members"]) != 1 or sc["members"][0]["action"] != act:
                continue
            ex = np.load(os.path.join(root, "extras", it["id"] + ".npz"))
            j2 = ex["joints2d"][0]
            inside = np.mean((j2[..., 0] > 4) & (j2[..., 0] < W0 - 4) & (j2[..., 1] > 4) & (j2[..., 1] < H0 - 4))
            if inside < 0.98:
                continue
            el, ang = view_of(ex["joints3d"][0], ex["cam_eye"])
            score = max(el / 30.0, (ang - 60) / 90.0)  # 30 deg up, or 150 deg round to the back, both score 1
            if best is None or score > best[0]:
                best = (score, it["id"], el, ang)
        picks[act] = best
    return picks


def other_takes(spec, scenes, iid, act, n_people_key):
    """A test take by another person of the same action, and one of a different action (for the pose-error scale)."""
    me = n_people_key(iid)
    same = diff = None
    for it in spec["items"]:
        if it["split"] != "test" or n_people_key(it["id"]) == me:
            continue
        a = scenes[it["id"]]["members"][0]["action"]
        if a == act and same is None:
            same = it["id"]
        if a != act and diff is None and a in ("boxing", "walking", "handwaving", "running"):
            diff = it["id"]
    return same, diff


def make(tag, iid, true_act, raw, k, real, reperf_c, meta, proj, out, view_txt, rec_txt, refs, note=None):
    """Everything shared by both sources once the clip is loaded. Returns the metrics row."""
    params = canon_params(real)
    real_c = skel.canonicalize([real])[0]
    back = uncanon(real_c, params)
    err_inv = float(np.abs(back[:, 0] - real[:, 0]).max())
    assert err_inv < 1e-3, f"uncanon does not invert canonicalize: {err_inv:.4f} m"
    reperf_w = uncanon(reperf_c, params)
    row = dict(id=iid, true_action=true_act, reperformed_action=meta["action"], path_m=round(path_m(reperf_w, real), 3),
               pose_cm=round(pa_cm(reperf_w, real), 1),
               canon_path_m=round(path_m(reperf_c, real_c), 3), inverse_check_m=err_inv, view=view_txt, **refs)
    p_real, p_ghost = proj(real), proj(reperf_w)
    box = crop_box(np.concatenate([p_real, p_ghost], 1))
    orig = crop_frames(raw, box, k)
    zoom = float(W0 / box[0, 2])
    to_disp = lambda p: (p - box[:, None, :2]) * (W0 * S / box[:, None, 2:3])  # noqa: E731
    row["crop_zoom"] = round(zoom, 2)
    agree = "matches" if meta["action"] == true_act else "DIFFERS from"
    labels = [[(f"original ({true_act})" + (f", zoomed {zoom:.1f}x, following" if zoom > 1.05 else ""), (255, 255, 255)), (view_txt, (180, 180, 180))],
              [("real motion, view-free stick figure", REAL), ("(not private: identifies people)", (180, 180, 180))],
              [(f"re-performance: \"{meta['action']}\"", GHOST), (f"{rec_txt}; {agree} truth", (180, 180, 180))]]
    sb = side_by_side(orig, real, reperf_w, labels)
    gh = ghost(orig, to_disp(p_real), to_disp(p_ghost), [
        (f"cyan: real motion{note or ''}", REAL),
        (f"orange: Kimodo re-performance (\"{meta['action']}\")", GHOST),
        (f"path {row['path_m']:.2f} m apart, pose error {row['pose_cm']:.0f} cm (PA-MPJPE)", (220, 220, 220)),
        ("ghost uses the standard body size: limb lengths won't match the person", (180, 180, 180))]
        + ([("cyan smaller than the person = perceived depth too far", (180, 180, 180))] if note else []))
    for name, v in (("side", sb), ("ghost", gh)):
        write_mp4(os.path.join(out, f"{tag}_{name}.mp4"), v)
        write_gif(os.path.join(out, f"{tag}_{name}.gif"), v)
    return row


def run_synth(root, arm, out):
    root, arm = root.rstrip("/"), arm.rstrip("/")
    spec = json.load(open(os.path.join(root, "dataset.json")))
    scenes = {s["id"]: s for s in json.load(open(os.path.join(root, "scenes.json")))}
    rp = Reperformer()
    rows = []
    for act, (score, iid, el, ang) in pick_synth(root, spec, scenes).items():
        ex = np.load(os.path.join(root, "extras", iid + ".npz"))
        real = ex["joints3d"][0].astype(np.float32)
        err2d = float(np.abs(project_true_cam(real, ex) - ex["joints2d"][0]).max())
        assert err2d < 1.0, f"true camera does not reproject the renderer's 2D joints: {err2d:.2f} px"
        reperf_c, meta = rp(os.path.join(arm, "motions", scenes[iid]["source"] + "_m0.npz"))
        pid = lambda i: i.split("_")[0]  # noqa: E731
        same, diff = other_takes(spec, scenes, iid, act, pid)
        refs = dict(ref_same_action_cm=round(pa_cm(np.load(os.path.join(root, "extras", same + ".npz"))["joints3d"][0], real), 1),
                    ref_other_action_cm=round(pa_cm(np.load(os.path.join(root, "extras", diff + ".npz"))["joints3d"][0], real), 1),
                    ref_ids=[same, diff], reproject_px=err2d)
        raw = np.load(os.path.join(root, "src", iid + ".npy"))
        rows.append(make(f"syn_{act}", iid, act, raw, 1.0, real, reperf_c, meta, lambda w: project_true_cam(w, ex), out,
                         f"camera {el:.0f} deg up, {ang:.0f} deg from front", "action recognised from the motion", refs))
        print(json.dumps(rows[-1]), flush=True)
    return rows


def run_kth(root, arm, out, ids):
    from . import perceive as Pc
    root, arm = root.rstrip("/"), arm.rstrip("/")
    spec = json.load(open(os.path.join(root, "dataset.json")))
    scenes = {s["id"]: s for s in json.load(open(os.path.join(root, "scenes.json")))}
    first = {}
    for it in spec["items"]:  # the arm generated one motion per video, from its first segment (see JOURNAL)
        first.setdefault(it["groups"]["source"], it["id"])
    P, rp, rows = Pc.Perceiver(depth="b"), Reperformer(), []
    for iid in ids:
        src = scenes[iid]["source"]
        assert first[src] == iid, f"{iid}: the stored motion of {src} was generated from {first[src]}"
        act = scenes[iid]["members"][0]["action"]
        rgb = np.load(os.path.join(root, "frames", iid + ".npy"))
        res = P(up(rgb, 2))  # what rdemo.kth_real perceived: 240x320
        k = int(np.argmax([tr["seen"] * np.ptp(tr["kp"][:, :, 1], axis=1).mean() for tr in res["tracks"]]))
        real = res["people"][k].astype(np.float32)
        stored = np.load(os.path.join(root, "extras", iid + ".npz"))["joints3d"][0]
        rerun_m = float(np.abs(real - stored).max())
        if rerun_m > 0.05:  # the re-performance followed the stored joints' path: keep those, with the new camera
            print(f"{iid}: re-run perception differs from the stored joints by {rerun_m:.3f} m; using stored joints", flush=True)
            real = stored.astype(np.float32)
        up_, f = res["up"], res["f"]
        kp = res["tracks"][k]["kp"]
        pel2d = (kp[:, 11] + kp[:, 12]) / 2
        err2d = float(np.median(np.linalg.norm(project_perceived(real, up_, f)[:, 0] - pel2d, axis=1)))
        reperf_c, meta = rp(os.path.join(arm, "motions", src + "_m0.npz"))
        pid = lambda i: i.split("_")[0]  # noqa: E731
        same, diff = other_takes(spec, scenes, iid, act, pid)
        ld = lambda i: np.load(os.path.join(root, "extras", i + ".npz"))["joints3d"][0]  # noqa: E731
        tilt = float(np.degrees(np.arccos(np.clip(-up_[1], -1, 1))))
        refs = dict(ref_same_action_cm=round(pa_cm(ld(same), real), 1), ref_other_action_cm=round(pa_cm(ld(diff), real), 1),
                    ref_ids=[same, diff], rerun_vs_stored_m=rerun_m, pelvis_reproject_px=err2d, f_px=f, up=up_.tolist())
        rows.append(make(f"kth_{act}", iid, act, rgb, 0.5, real, reperf_c, meta, lambda w: project_perceived(w, up_, f), out,
                         f"KTH; estimated camera tilt {tilt:.0f} deg, f {f:.0f} px", "recognised from perceived motion", refs,
                         note=" (perceived 3D, reprojected)"))
        print(json.dumps(rows[-1]), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["synth", "kth"])
    ap.add_argument("root")
    ap.add_argument("arm")
    ap.add_argument("out")
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = run_synth(a.root, a.arm, a.out) if a.source == "synth" else run_kth(a.root, a.arm, a.out, a.ids.split(","))
    json.dump(rows, open(os.path.join(a.out, f"metrics_{a.source}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
