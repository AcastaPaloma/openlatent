"""Put a Kimodo motion on a persona's body: habits, tempo, SOMA-X skinning with the persona's shape, grounding.

A Kimodo motion is stored as local joint rotations on the 77-joint SOMA skeleton plus the root (hips) trajectory.
Everything here is CPU-only and takes ~0.1 s per clip, so it runs on the laptop as well as on the VM.
"""

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from .personas import BONE_GROUPS

UP = np.array([0.0, 1.0, 0.0])

# Body regions for colouring, picked by the dominant skinning joint of each vertex.
REGIONS = ("shirt", "trousers", "skin", "hair", "shoes")
_SKIN_PARTS = ("Hand", "Thumb", "Index", "Middle", "Ring", "Pinky", "ForeArm", "Head", "Jaw", "Eye", "Neck")


def _region_of(joint):
    if any(p in joint for p in ("Foot", "Toe")):
        return "shoes"
    if any(p in joint for p in _SKIN_PARTS):
        return "skin"
    if joint in ("Root", "Hips") or "Leg" in joint or "Shin" in joint:
        return "trousers"
    return "shirt"


def load_motion(path_or_dict):
    """Kimodo .npz (model output, 77 joints, or the bundled 30-joint examples) -> dict(local (T,77,3,3), root (T,3), fps)."""
    from kimodo.skeleton import SOMASkeleton30, SOMASkeleton77, global_rots_to_local_rots
    d = dict(np.load(path_or_dict)) if isinstance(path_or_dict, str) else path_or_dict
    if "local_rotvec" in d:  # kimodo_lab.generate output
        rv = d["local_rotvec"]
        local = R.from_rotvec(rv.reshape(-1, 3)).as_matrix().reshape(rv.shape[:2] + (3, 3)).astype(np.float32)
        root = np.asarray(d["root_positions"], np.float32)
    elif "local_rot_mats" in d and d["local_rot_mats"].shape[-3] == 77:
        local = np.asarray(d["local_rot_mats"], np.float32)
        root = np.asarray(d.get("root_positions", d["posed_joints"][:, 0]), np.float32)
    else:
        sk30 = SOMASkeleton30()
        g = torch.as_tensor(d["global_rot_mats"]).float()
        local = sk30.to_SOMASkeleton77(global_rots_to_local_rots(g, sk30)).numpy()
        root = np.asarray(d["posed_joints"][:, sk30.root_idx], np.float32)
    return dict(local=local, root=root, fps=float(d.get("fps", 30.0)))


class Body:
    def __init__(self, device="cpu", low_lod=True):
        from kimodo.skeleton import SOMASkeleton77
        from soma import SOMALayer
        self.sk = SOMASkeleton77()
        self.names = list(self.sk.bone_order_names)
        self.parents = self.sk.joint_parents.numpy()
        self.L = SOMALayer(identity_model_type="soma", device=device, low_lod=low_lod)
        self.faces = self.L.faces.numpy().astype(np.int64)
        self.scale_names = list(self.L.scale_param_names)
        pub = [str(n) for n in self.L._public_joint_names]
        dom = self.L.public_skinning_weights().argmax(1).numpy()
        region = np.array([REGIONS.index(_region_of(pub[j])) for j in dom])
        # hair: top of the head in the neutral rest pose
        self.L.prepare_identity(torch.zeros(1, self.L.num_shape_components))
        rest = self._pose(np.repeat(self.sk.relaxed_hands_rest_pose.numpy()[None], 1, 0), np.zeros((1, 3), np.float32))
        v0, j0 = rest
        head = j0[0, self.names.index("Head")]
        is_head = np.isin(dom, [pub.index(n) for n in ("Head", "HeadEnd", "Jaw", "LeftEye", "RightEye") if n in pub])
        region[is_head & (v0[0, :, 1] > head[1] + 0.07)] = REGIONS.index("hair")
        self.region = region
        # order of `skin(...)[1]` joints: the 77-joint SOMA skeleton (SOMA's public list has an extra leading 'Root'
        # that pose() does not return; using it shifted every name lookup by one joint until 2026-11-17 16:20)
        self.joint_names = list(self.names)
        self.face_region = np.array([np.bincount(r, minlength=len(REGIONS)).argmax() for r in region[self.faces]])
        self._neutral_hip = float(j0[0, 0, 1] - v0[0, :, 1].min())
        self._key = None

    # ---------------------------------------------------------------- kinematics
    def _subtree(self, name):
        root = self.names.index(name)
        out = [root]
        for j in range(len(self.parents)):
            p = j
            while p >= 0 and p != root:
                p = self.parents[p]
            if p == root and j != root:
                out.append(j)
        return np.array(sorted(set(out)))

    def _globals(self, local, root):
        g, pos, _ = self.sk.fk(torch.as_tensor(local), torch.as_tensor(root))
        return g.numpy(), pos.numpy()

    def _locals(self, glob):
        from kimodo.skeleton import global_rots_to_local_rots
        return global_rots_to_local_rots(torch.as_tensor(glob), self.sk).numpy()

    def frame_axes(self, pos):
        """Per-frame character axes from joint positions: forward, left (horizontal, unit)."""
        left = pos[:, self.names.index("LeftLeg")] - pos[:, self.names.index("RightLeg")]
        left[:, 1] = 0
        left /= np.linalg.norm(left, axis=1, keepdims=True) + 1e-8
        fwd = np.cross(left, UP)
        return fwd, left

    def apply_habit(self, local, root, habit):
        """Habits as world-space rotations of joint subtrees, so they read the same in every action."""
        local = local.copy()
        # arm-swing amplitude: scale each arm joint's rotation away from its clip mean
        g = float(habit["swing_gain"])
        if abs(g - 1) > 1e-3:
            for n in ("LeftArm", "RightArm", "LeftForeArm", "RightForeArm"):
                j = self.names.index(n)
                rot = R.from_matrix(local[:, j])
                mean = rot.mean()
                local[:, j] = (mean * R.from_rotvec((mean.inv() * rot).as_rotvec() * g)).as_matrix()
        glob, pos = self._globals(local, root)
        fwd, left = self.frame_axes(pos)
        lateral = np.cross(UP, fwd)  # rotating +up toward +forward about this axis is a forward lean
        moves = [("Spine1", lateral, habit["lean_deg"]), ("Neck1", lateral, habit["head_deg"]),
                 ("LeftArm", np.cross(-UP, left), habit["carry_deg"]), ("RightArm", np.cross(-UP, -left), habit["carry_deg"])]
        for name, axis, deg in moves:
            if abs(deg) < 1e-3:
                continue
            rot = R.from_rotvec(axis * np.deg2rad(deg)).as_matrix()  # (T,3,3)
            sub = self._subtree(name)
            glob[:, sub] = np.einsum("tij,tkjl->tkil", rot, glob[:, sub])
        return self._locals(glob).astype(np.float32)

    @staticmethod
    def retime(local, root, fps_in, fps_out, seconds, tempo=1.0):
        """Resample to `fps_out` for `seconds`, playing the source `tempo` times faster (slerp per joint)."""
        T = local.shape[0]
        t_src = np.arange(T) / fps_in
        t_out = np.clip(np.arange(int(round(seconds * fps_out))) / fps_out * tempo, 0, t_src[-1])
        out = np.empty((len(t_out),) + local.shape[1:], np.float32)
        for j in range(local.shape[1]):
            out[:, j] = Slerp(t_src, R.from_matrix(local[:, j]))(t_out).as_matrix()
        r = np.stack([np.interp(t_out, t_src, root[:, k]) for k in range(3)], 1).astype(np.float32)
        return out, r

    # ---------------------------------------------------------------- skinning
    def _set_identity(self, persona):
        key = (tuple(persona.shape), tuple(sorted(persona.bones.items())))
        if key == self._key:
            return
        scales = np.ones(len(self.scale_names), np.float32)
        for grp, ratio in persona.bones.items():
            for n in BONE_GROUPS[grp]:
                if n in self.scale_names:
                    scales[self.scale_names.index(n)] = ratio
        self.L.prepare_identity(torch.tensor([persona.shape], dtype=torch.float32), scale_params=torch.tensor(scales)[None])
        self._key = key
        v, j = self._pose(self.sk.relaxed_hands_rest_pose.numpy()[None], np.zeros((1, 3), np.float32))
        self._hip = float(j[0, 0, 1] - v[0, :, 1].min())
        self._rest_root = j[0, 0]

    def _pose(self, local, transl):
        with torch.inference_mode():
            out = self.L.pose(torch.as_tensor(local, dtype=torch.float32), transl=torch.as_tensor(transl, dtype=torch.float32),
                              pose2rot=False)
        return out.vertices.numpy(), out.joints.numpy()

    def skin(self, local, root, persona):
        """Vertices (T,V,3) and joints (T,J,3) in metres, y up, feet on y=0 at the clip's contact frames."""
        self._set_identity(persona)
        s = self._hip / self._neutral_hip  # longer legs cover more ground per stride and carry the hips higher
        target = root.copy()
        target[:, [0, 2]] = root[0, [0, 2]] + (root[:, [0, 2]] - root[0, [0, 2]]) * s
        target[:, 1] = root[:, 1] * s
        v, j = self._pose(local, target - self._rest_root)
        floor = np.percentile(v[:, :, 1].min(1), 5)
        v[..., 1] -= floor
        j[..., 1] -= floor
        return v, j


def orient(local, root, body, heading_deg):
    """Rotate a clip about the vertical so the character starts facing `heading_deg` (0 = +x, 90 = +z, toward a camera
    at +z), with the root starting at x = z = 0."""
    _, pos = body._globals(local, root)
    f = body.frame_axes(pos[:5])[0].mean(0)
    target = np.deg2rad(heading_deg)
    theta = np.arctan2(f[2], f[0]) - target  # R_y(theta) maps a heading angle phi to phi - theta
    rot = R.from_rotvec([0.0, theta, 0.0])
    local = local.copy()
    local[:, 0] = (rot * R.from_matrix(local[:, 0])).as_matrix()
    root = rot.apply(root - root[:1] * np.array([1, 0, 1])).astype(np.float32)
    _, pos2 = body._globals(local, root)
    f2 = body.frame_axes(pos2[:5])[0].mean(0)
    assert np.dot(f2, [np.cos(target), 0, np.sin(target)]) > 0.9, "orient: heading not reached"
    return local.astype(np.float32), root
