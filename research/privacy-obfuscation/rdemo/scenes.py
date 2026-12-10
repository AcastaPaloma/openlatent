"""Multi-view, multi-person scenes from Kimodo motions (CPU; runs in ~/klab/venv).

A scene is one or more (persona, motion) pairs placed on the floor and filmed by one camera. Cameras are drawn far
beyond the KTH-like setup of kimodo_lab (side view, eye level, +-20 deg): any azimuth around the group, elevation
from -5 deg (low tripod) to 55 deg (ceiling corner), 3-7 m away, 40-60 deg field of view. Rooms (wall/floor colour,
texture, light) are drawn per scene, independent of identity, unless `room_of` ties a room to a person (the KTH /
Charades confound: everyone films in their own place).

Every scene saves frames and an extras file with what a perfect perception stack would know: per-person world
joints (H36M layout), the camera path, and per-person headings, so obfuscators can be run from ground truth.
"""

import hashlib
import os

import numpy as np

FPS, SECONDS = 25.0, 4.0
LOCOMOTION = ("jogging", "running", "walking")


def rng_for(*parts):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "little"))


def draw_camera(r, kind="random"):
    """kind: random   anywhere (the deployment condition)
             standard KTH-like: near side/front, eye level (what earlier experiments trained on)
             novel    high or behind: what `standard` never shows"""
    if kind == "standard":
        return dict(azimuth=float(r.uniform(-20, 20)), elevation=float(r.uniform(0, 8)), distance=float(r.uniform(3.8, 4.4)),
                    fov=40.0, height=1.0)
    if kind == "novel":
        if r.random() < 0.5:  # high corner, any direction
            az, el = r.uniform(0, 360), r.uniform(30, 55)
        else:  # low/mid, from behind or the far side
            az, el = r.uniform(110, 250), r.uniform(-5, 25)
        return dict(azimuth=float(az), elevation=float(el), distance=float(r.uniform(3.0, 7.0)), fov=float(r.uniform(40, 60)),
                    height=float(r.uniform(0.6, 1.2)))
    return dict(azimuth=float(r.uniform(0, 360)), elevation=float(r.uniform(-5, 55)), distance=float(r.uniform(3.0, 7.0)),
                fov=float(r.uniform(40, 60)), height=float(r.uniform(0.6, 1.2)))


def draw_room(r):
    tint = r.uniform(-40, 40, 3)
    base_wall = r.uniform(120, 230)
    base_floor = r.uniform(80, 170)
    return dict(wall=[int(np.clip(base_wall + tint[i], 0, 255)) for i in range(3)],
                floor=[int(np.clip(base_floor + tint[i] * 0.8, 0, 255)) for i in range(3)],
                texture_amp=float(r.uniform(4, 16)), texture_seed=int(r.integers(1 << 30)),
                light=[float(r.uniform(-0.8, 0.8)), 0.8, float(r.uniform(0.1, 0.8))],
                noise=float(r.uniform(1.0, 4.0)), jpeg=int(r.integers(45, 90)))


def layout(r, actions):
    """Floor placement for len(actions) people: (heading_deg, (x, z) offset) each. Locomotion goes along +-x in its own
    lane; in-place actions stand on spots >= 1.3 m apart, roughly facing the same way (a group, not a crowd)."""
    out, spots = [], []
    lanes = list(r.permutation([-1.6, -0.5, 0.6, 1.7]))
    for a in actions:
        if a in LOCOMOTION:
            heading = float(r.choice([0.0, 180.0]) + r.uniform(-12, 12))
            z = lanes.pop() + r.uniform(-0.15, 0.15)
            x = float(r.uniform(-1.0, 1.0))
            out.append((heading, (x, z)))
        else:
            for _ in range(100):
                p = r.uniform([-1.8, -1.4], [1.8, 1.4])
                if all(np.hypot(*(p - q)) > 1.3 for q in spots):
                    break
            spots.append(p)
            out.append((float(90.0 + r.uniform(-35, 35)), (float(p[0]), float(p[1]))))
    return out


_BODY = None


def init_worker():
    global _BODY
    import torch
    torch.set_num_threads(1)
    from kimodo_lab.body import Body
    _BODY = Body()


def render_scene(members, cam_d, room, H=240, W=320):
    """members: list of dict(motion=path, persona=Persona, heading=deg, offset=(x, z)).
    -> frames (T,H,W,3) uint8, extras dict."""
    from kimodo_lab import body as B
    from kimodo_lab import render as Rn

    from . import skel
    b = _BODY
    names = list(b.joint_names) if hasattr(b, "joint_names") else None
    verts, faces, cols, joints, heads = [], [], [], [], []
    nv = 0
    for m in members:
        mo = B.load_motion(m["motion"])
        loc, root = B.orient(mo["local"], mo["root"], b, m["heading"])
        loc = b.apply_habit(loc, root, m["persona"].habit)
        loc, root = b.retime(loc, root, mo["fps"], FPS, SECONDS, m["persona"].habit["tempo"])
        v, j = b.skin(loc, root, m["persona"])
        off = np.array([m["offset"][0], 0.0, m["offset"][1]], np.float32)
        v, j = v + off, j + off
        verts.append(v)
        faces.append(b.faces + nv)
        nv += v.shape[1]
        cols.append(Rn.face_colors(b, m["persona"].look))
        joints.append(skel.from_soma(j, names or _soma_names()))
        heads.append(m["heading"])
    V = np.concatenate(verts, 1)
    F = np.concatenate(faces, 0)
    C = np.concatenate(cols, 0)
    cam = Rn.Camera(H=H, W=W, ss=1, fov_deg=cam_d["fov"], distance=cam_d["distance"], height=cam_d["height"],
                    azimuth_deg=cam_d["azimuth"], elevation_deg=cam_d["elevation"], light_dir=tuple(room["light"]),
                    wall=tuple(room["wall"]), floor=tuple(room["floor"]), texture_amp=room["texture_amp"],
                    texture_seed=room["texture_seed"])
    track = V.mean(1)
    ex = Rn.render_clip(V, F, C, cam, track=track, joints={f"p{i}": jj for i, jj in enumerate(joints)}, extras=True)
    frames = Rn.degrade(ex["frames"], room["noise"], room["jpeg"], seed=room["texture_seed"])
    cams, f = Rn.camera_path(V, cam, track)
    extras = dict(joints3d=np.stack(joints).astype(np.float32),                       # (P,T,17,3) world, metres
                  joints2d=np.stack([ex["joints2d"][f"p{i}"] for i in range(len(joints))]),  # (P,T,17,2) pixels
                  mask=(ex["mask"] * 255).astype(np.uint8),
                  cam_eye=np.stack([c[0] for c in cams]).astype(np.float32), cam_R=np.stack([c[1] for c in cams]).astype(np.float32),
                  cam_f=np.float32(f / cam.ss), heading=np.array(heads, np.float32), H=np.int32(H), W=np.int32(W))
    return frames, extras


_NAMES = None


def _soma_names():
    global _NAMES
    if _NAMES is None:
        import json
        _NAMES = json.load(open(os.path.join(os.path.dirname(__file__), "..", "kimodo_lab", "joint_names.json")))
    return _NAMES
