"""Kimodo Identity Lab: personas are reproducible and channels switch off cleanly; the rasteriser and obfuscators keep
their shapes; with SOMA-X + Kimodo installed, rendering keeps identity cues where they belong.
Run from research/privacy-obfuscation: python -m pytest tests/test_kimodo_lab.py"""

import importlib.util

import numpy as np
import pytest

from kimodo_lab import obfuscate as O
from kimodo_lab import personas as P
from kimodo_lab import render as Rn

HAS_BODY = importlib.util.find_spec("soma") is not None and importlib.util.find_spec("kimodo") is not None


def test_roster_is_deterministic_and_distinct():
    a, b = P.roster(16, seed=0), P.roster(16, seed=0)
    assert [x.shape for x in a] == [x.shape for x in b]
    assert len({p.style for p in a}) == 16, "every persona gets its own style clause"
    assert len({tuple(p.shape[:8]) for p in a}) == 16
    assert P.roster(4, seed=1)[0].shape != a[0].shape


def test_only_neutralises_other_channels():
    p = P.roster(3)[2]
    body = p.only("body")
    assert body.shape == p.shape and body.style == "" and body.habit == P.neutral_habit()
    assert body.look == {k: list(v) for k, v in P.NEUTRAL_LOOK.items()}
    none = p.only()
    assert all(v == 0 for v in none.shape) and all(v == 1.0 for v in none.bones.values()) and none.channels == []
    # two different people with every channel off are identical except for their id/name
    q = P.roster(5)[4].only()
    assert (none.shape, none.bones, none.style, none.habit, none.look) == (q.shape, q.bones, q.style, q.habit, q.look)


def test_prompt_carries_style_only_when_on():
    p = P.roster(1)[0]
    assert p.prompt("walks forward").endswith(p.style + ".")
    assert p.only("look").prompt("walks forward") == "A person walks forward."


def test_rasterize_depth_order():
    # two overlapping triangles: the nearer (z=1) must win the shared pixels
    xy = np.array([[10, 10], [50, 10], [10, 50], [10, 10], [50, 10], [10, 50]], float)
    z = np.array([2, 2, 2, 1, 1, 1], float)
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    ibuf, zbuf = Rn.rasterize(xy, z, faces, 64, 64)
    assert ibuf[20, 20] == 1 and zbuf[20, 20] == pytest.approx(1.0)
    assert ibuf[60, 60] == -1


def test_obfuscators_keep_shape():
    T, H, W = 8, 120, 160
    x = np.random.default_rng(0).integers(0, 255, (T, H, W, 3), dtype=np.uint8)
    j = np.full((T, 78, 2), 60.0)
    ex = dict(mask=np.zeros((T, H, W), np.uint8), j2d_true=j, j2d_canon=j, j2d_canon_hips=j)
    names = ["Root", "Hips", "Spine1"] + [f"j{i}" for i in range(75)]
    for k in O.CATALOGUE:
        o = O.apply(k, x, ex, names)
        assert o.shape == x.shape and o.dtype == np.uint8, k


@pytest.mark.skipif(not HAS_BODY, reason="needs SOMA-X and Kimodo (kimodo_lab env)")
def test_height_cue_survives_rendering():
    """Fixed metric camera: a taller persona covers more rows than a shorter one in the same pose."""
    from kimodo.skeleton import SOMASkeleton77

    from kimodo_lab import body as B
    b = B.Body()
    T = 4
    local = np.repeat(SOMASkeleton77().relaxed_hands_rest_pose.numpy()[None], T, 0).astype(np.float32)
    root = np.tile(np.array([[0, 0.95, 0]], np.float32), (T, 1))
    rows = []
    for pc0 in (-2.0, 2.0):
        p = P.roster(1)[0].only("body")
        p.shape = [pc0] + [0.0] * 127
        v, _ = b.skin(local, root, p)
        out = Rn.render_clip(v, b.faces, Rn.face_colors(b, p.look), Rn.Camera(follow=False), extras=True)
        rows.append((out["mask"][0].max(1) > 0.5).sum())
    assert rows[1] > rows[0] + 5


@pytest.mark.skipif(not HAS_BODY, reason="needs SOMA-X and Kimodo (kimodo_lab env)")
def test_joint_names_match_skinned_joints():
    """Name lookups must index the joints skin() returns (an off-by-one 'Root' once shifted every stick-figure limb)."""
    import json
    import os

    from kimodo.skeleton import SOMASkeleton77

    from kimodo_lab import body as B
    b = B.Body()
    local = SOMASkeleton77().relaxed_hands_rest_pose.numpy()[None].astype(np.float32)
    _, j = b.skin(local, np.array([[0, 0.95, 0]], np.float32), P.roster(1)[0].only())
    names = json.load(open(os.path.join(os.path.dirname(O.__file__), "joint_names.json")))
    assert len(names) == j.shape[1] == len(b.joint_names)
    assert j[0, names.index("HeadEnd"), 1] > j[0, names.index("Head"), 1] > j[0, names.index("Hips"), 1]
    assert j[0, names.index("LeftToeBase"), 1] < j[0, names.index("LeftShin"), 1]
