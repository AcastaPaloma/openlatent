"""Bake the explainer film's actors: real Kimodo motions skinned on SOMA-X bodies (kimodo_lab env), written as
Blender point caches (.pc2) plus stick-figure tubes built from the same joints. Coordinates are converted to
Blender's z-up frame: (x, y, z)_kimodo -> (x, -z, y). Heading 90 faces a camera standing at -y.

    python -m kimodo_lab.film.bake <demo_data> <open_dir> <out>
      demo_data: kimodo_lab/demo/data (strong roster, KTH actions, take 3)
      open_dir:  a folder with a few open-prompt motions + personas_open.json (subtle roster)
"""

import json
import os
import struct
import sys

import numpy as np

from .. import body as B
from .. import personas as P
from ..obfuscate import LIMBS

FPS = 30


def to_blender(x):
    return np.stack([x[..., 0], -x[..., 2], x[..., 1]], -1).astype(np.float32)


def write_pc2(path, frames):
    frames = np.ascontiguousarray(frames, np.float32)
    T, V, _ = frames.shape
    with open(path, "wb") as f:
        f.write(b"POINTCACHE2\0" + struct.pack("<iiffi", 1, V, 0.0, 1.0, T))
        f.write(frames.tobytes())


def _ring(n=6):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([np.cos(a), np.sin(a)], 1)


def stick_mesh(joints, names, r=0.022, head_r=0.085):
    """Joints (T,J,3) in Blender coords -> per-frame vertices (T,V,3) and faces of hexagonal tubes per limb plus a
    low-poly head ball. Topology is fixed, so it plays through a mesh cache."""
    idx = {n: i for i, n in enumerate(names)}
    pairs = [(idx[a], idx[b]) for a, b in LIMBS if a in idx and b in idx and not (a == "Head" and b == "HeadEnd")]
    ring = _ring()
    n = len(ring)
    T = joints.shape[0]
    verts, faces = [], []
    off = 0
    for a, b in pairs:
        pa, pb = joints[:, a], joints[:, b]
        d = pb - pa
        d /= np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9
        up = np.where(np.abs(d[:, 2:3]) > 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 0, 1.0]]))
        u = np.cross(d, up)
        u /= np.linalg.norm(u, axis=-1, keepdims=True) + 1e-9
        w = np.cross(d, u)
        circ = ring[None, :, :1] * u[:, None] + ring[None, :, 1:] * w[:, None]  # (T,n,3)
        verts.append(np.concatenate([pa[:, None] + r * circ, pb[:, None] + r * circ], 1))
        for k in range(n):
            k2 = (k + 1) % n
            faces.append([off + k, off + k2, off + n + k2, off + n + k])
        faces.append(list(range(off + n - 1, off - 1, -1)))
        faces.append(list(range(off + n, off + 2 * n)))
        off += 2 * n
    # head ball (UV sphere 10x6) between Head and HeadEnd
    c = 0.5 * (joints[:, idx["Head"]] + joints[:, idx["HeadEnd"]])
    lat, lon = 6, 10
    pts = [(0, 0, -1)]
    for i in range(1, lat):
        th = np.pi * i / lat
        for j in range(lon):
            ph = 2 * np.pi * j / lon
            pts.append((np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), -np.cos(th)))
    pts.append((0, 0, 1))
    pts = np.array(pts)
    verts.append(c[:, None] + head_r * pts[None])
    base = off
    for j in range(lon):
        faces.append([base, base + 1 + (j + 1) % lon, base + 1 + j])
    for i in range(lat - 2):
        for j in range(lon):
            a0 = base + 1 + i * lon + j
            a1 = base + 1 + i * lon + (j + 1) % lon
            faces.append([a0, a1, a1 + lon, a0 + lon])
    top = base + len(pts) - 1
    for j in range(lon):
        a0 = base + 1 + (lat - 2) * lon + j
        a1 = base + 1 + (lat - 2) * lon + (j + 1) % lon
        faces.append([a0, a1, top])
    return np.concatenate(verts, 1).astype(np.float32), faces


def bake(b, out, name, motion, persona, channels=None, heading=90.0, inplace=False, seconds=8.0, kinds=("mesh",)):
    m = B.load_motion(motion)
    p = persona if channels is None else persona.only(*channels)
    loc, root = B.orient(m["local"], m["root"], b, heading)
    loc = b.apply_habit(loc, root, p.habit)
    src = len(m["local"]) / m["fps"]
    loc, root = b.retime(loc, root, m["fps"], FPS, seconds, tempo=p.habit["tempo"] * src / seconds * 0.98)
    v, j = b.skin(loc, root, p)
    if inplace:
        drift = j[:, :1] - j[:1, :1]
        drift[..., 1] = 0
        v, j = v - drift, j - drift
    rec = dict(name=name, frames=len(v), look=p.look, kinds=[])
    if "mesh" in kinds:
        vb = to_blender(v)
        write_pc2(os.path.join(out, f"{name}.pc2"), vb)
        np.savez_compressed(os.path.join(out, f"{name}_mesh.npz"), v0=vb[0], faces=b.faces, region=b.face_region)
        rec["kinds"].append("mesh")
    for kind, jj in (("stick", j), ("canon", None)):
        if kind not in kinds:
            continue
        if kind == "canon":
            neutral = p.only(*[c for c in p.channels if c != "body"])
            _, jj = b.skin(loc, root, neutral)
            if inplace:
                d = jj[:, :1] - jj[:1, :1]
                d[..., 1] = 0
                jj = jj - d
        sv, sf = stick_mesh(to_blender(jj), b.joint_names)
        write_pc2(os.path.join(out, f"{name}_{kind}.pc2"), sv)
        json.dump(dict(v0=sv[0].tolist(), faces=sf), open(os.path.join(out, f"{name}_{kind}.json"), "w"))
        rec["kinds"].append(kind)
    rec["root"] = to_blender(j[:, 0]).tolist()
    return rec


def main():
    demo, opend, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    b = B.Body(low_lod=False)
    strong = P.load(os.path.join(demo, "personas.json"))
    subtle = P.load(os.path.join(opend, "personas_open.json"))
    mot = lambda kind, pid, act: os.path.join(demo, "motions", kind, f"{pid:02d}_{act}_3.npz")
    acts = []
    A = lambda *a, **k: acts.append(bake(b, out, *a, **k)) or print("baked", a[0], flush=True)
    # 00 title / 10 outro
    A("hero", mot("styled", 5, "walking"), strong[5], heading=70, inplace=True, seconds=6.0)
    A("outro", mot("styled", 5, "walking"), strong[5], heading=-90, inplace=False, seconds=7.0)
    # 01 lineup / 02 control
    for i, pid in enumerate([0, 1, 2, 3, 4, 6]):
        A(f"line{i}", mot("styled", pid, "walking"), strong[pid], heading=80, inplace=True, seconds=8.5)
        A(f"ctrl{i}", mot("plain", pid, "walking"), strong[pid], channels=[], heading=80, inplace=True, seconds=7.5)
    # 03 what gives you away: person -> stick -> standardised stick (profile walk)
    A("cue", mot("styled", 2, "walking"), strong[2], heading=0, inplace=True, seconds=9.0, kinds=("mesh", "stick", "canon"))
    # 04 calibration: two stick figures
    A("cal0", mot("styled", 7, "walking"), strong[7], heading=60, inplace=True, seconds=7.5, kinds=("stick",))
    A("cal1", mot("styled", 9, "walking"), strong[9], heading=120, inplace=True, seconds=7.5, kinds=("stick",))
    # 05 pinned standardised stick
    A("pin", mot("styled", 4, "handwaving"), strong[4], heading=90, inplace=True, seconds=7.5, kinds=("canon",))
    # 06 re-synthesis: original walker vs Kimodo's re-performance from the path (neutral body)
    # the demo's cached path-only re-synthesis was made from person 7's jogging clip (paths agree within ~19 cm)
    A("rs_src", mot("styled", 7, "jogging"), strong[7], heading=0, inplace=False, seconds=8.5)
    rs = os.path.join(demo, "live", "rs_root_b07a3742e87aaaa4.npz")
    A("rs_new", rs, strong[7], channels=[], heading=0, inplace=False, seconds=8.5)
    # 07 background test: blacked-out people
    for i, (pid, act) in enumerate([(8, "boxing"), (10, "handwaving"), (11, "handclapping")]):
        A(f"bg{i}", mot("styled", pid, act), strong[pid], heading=90, inplace=True, seconds=8.0)
    # 08 forty movements
    for i, (f, pid) in enumerate([("00_cartwheel_0", 0), ("01_pushups_0", 1), ("02_salsa_0", 2)]):
        A(f"open{i}", os.path.join(opend, f + ".npz"), subtle[pid], heading=90 if i != 0 else 0, inplace=True,
          seconds=8.5)
    # 09 learned blurring: voxel body next to its plain stick figure
    A("bdq", os.path.join(opend, "03_jumpturn_0.npz"), subtle[3], heading=90, inplace=True, seconds=8.5,
      kinds=("mesh", "stick"))
    json.dump(acts, open(os.path.join(out, "actors.json"), "w"))
    print("done", len(acts), flush=True)


if __name__ == "__main__":
    main()
