"""Synthetic people with a known identity, for driving Kimodo motions.

Kimodo generates motion for one canonical SOMA skeleton, so on its own every clip shows the same "person". A persona
puts an identity back in, split into four channels that can be switched on independently:

    body    SOMA-X shape coefficients (build, height) and per-segment bone-length ratios (proportions)
    style   a movement-manner clause appended to every Kimodo prompt ("stiffly, keeping the upper body rigid")
    habit   a kinematic signature applied after generation: forward lean, head pitch, arm carriage, arm-swing
            amplitude and tempo; the same person keeps the same habits across every action
    look    clothing and skin colours used by the renderer

Variants switch channels off (`Persona.only(...)`), so a dataset can hold people who differ in one channel only.
Identity that an attacker recovers from such a dataset can then be attributed to one cue, which no real dataset
allows: in KTH, height, gait and clothing all change together with the person.

Everything is derived from (seed, index), so the same roster is rebuilt byte for byte on the laptop and on the VM.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field

import numpy as np

CHANNELS = ("body", "style", "habit", "look")

# Codenames, not people. Short so they fit under a video tile.
NAMES = ["Ash", "Birch", "Cedar", "Elm", "Fir", "Hazel", "Juniper", "Larch", "Maple", "Oak", "Pine", "Rowan",
         "Spruce", "Willow", "Yew", "Alder", "Aspen", "Beech", "Holly", "Linden", "Olive", "Poplar", "Sequoia", "Teak"]

# Movement manners that read naturally after any of the actions below. One per persona, never shared.
STYLES = [
    "in a relaxed, loose way",
    "stiffly, keeping the upper body rigid",
    "with big, energetic, exaggerated movements",
    "with small, careful movements",
    "with hunched shoulders, looking down",
    "confidently, with the chest out and head held high",
    "tiredly, as if exhausted",
    "with a slight limp on the right leg",
    "bouncily, with a spring in each movement",
    "aggressively and forcefully",
    "gracefully and smoothly, like a dancer",
    "nervously, in a jittery way",
    "slowly, like an elderly person",
    "briskly and efficiently",
    "with the arms held close to the body",
    "in a goofy, playful way",
    "lazily, barely putting in any effort",
    "with a wide stance and heavy steps",
    "cautiously, as if on a slippery floor",
    "proudly, with a straight back",
    "with a swaying, rolling motion",
    "precisely, like a soldier",
    "sluggishly, dragging the feet",
    "quickly and lightly",
]

# Milder manners, closer to how ordinary people differ (used with strength="subtle").
SUBTLE_STYLES = [
    "a little faster than usual", "a little slower than usual", "slightly stiffly", "with relaxed shoulders",
    "with a slight forward lean", "with the arms swinging a little more", "a bit heavily", "lightly",
    "calmly", "with a little bounce", "with slightly bent knees", "with a slightly wider stance",
    "casually", "with small, neat movements", "with the head slightly down", "with loose arms",
    "steadily", "a bit energetically", "with short steps", "with long steps", "smoothly", "a little hesitantly",
    "with the chest slightly forward", "with a straight posture",
]

# Clothing palettes (sRGB 0-255). Shirts and trousers are drawn independently so no two personas share both.
SHIRTS = [(178, 34, 34), (30, 90, 160), (40, 120, 70), (220, 170, 40), (120, 60, 140), (230, 230, 225), (35, 35, 40),
          (210, 110, 40), (90, 160, 190), (150, 150, 150), (200, 80, 130), (100, 80, 50)]
TROUSERS = [(40, 45, 70), (25, 25, 28), (110, 95, 70), (70, 75, 80), (150, 135, 105), (30, 60, 45), (90, 30, 30),
            (180, 180, 175)]
SKINS = [(241, 194, 170), (224, 172, 135), (198, 134, 96), (160, 104, 70), (120, 78, 52), (88, 58, 40)]
HAIR = [(30, 22, 18), (70, 45, 25), (140, 100, 50), (200, 170, 110), (120, 120, 120), (160, 60, 30)]

NEUTRAL_LOOK = dict(shirt=(150, 150, 150), trousers=(70, 75, 80), skin=(200, 160, 130), hair=(70, 55, 45),
                    shoes=(40, 40, 40))

# Bone-length groups (left/right kept symmetric). Values are SOMA scale_param_names.
BONE_GROUPS = {
    "upper_arm": ["LeftArm", "RightArm"],
    "forearm": ["LeftForeArm", "RightForeArm"],
    "shin": ["LeftShin", "RightShin"],
    "foot": ["LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"],
}


def _rng(seed, idx, what):
    h = hashlib.sha256(f"{seed}:{idx}:{what}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


@dataclass
class Persona:
    pid: int
    name: str
    shape: list            # 128 SOMA PCA coefficients (only the first `n_pc` non-zero)
    bones: dict            # BONE_GROUPS key -> length ratio
    style: str             # prompt clause; "" = no style
    habit: dict            # lean_deg, head_deg, carry_deg, swing_gain, tempo
    look: dict             # shirt, trousers, skin, hair, shoes (RGB)
    channels: list = field(default_factory=lambda: list(CHANNELS))

    def only(self, *keep):
        """This persona with every channel not in `keep` set to the neutral value shared by everyone."""
        for k in keep:
            assert k in CHANNELS, k
        p = Persona(**json.loads(json.dumps(asdict(self))))
        if "body" not in keep:
            p.shape = [0.0] * len(p.shape)
            p.bones = {k: 1.0 for k in BONE_GROUPS}
        if "style" not in keep:
            p.style = ""
        if "habit" not in keep:
            p.habit = neutral_habit()
        if "look" not in keep:
            p.look = {k: list(v) for k, v in NEUTRAL_LOOK.items()}
        p.channels = list(keep)
        return p

    def prompt(self, action_phrase):
        s = f"A person {action_phrase}"
        return f"{s} {self.style}." if self.style else f"{s}."

    def card(self):
        """Human-readable summary for the UI."""
        h = self.habit
        return dict(pid=self.pid, name=self.name, channels=self.channels, style=self.style or "(none)",
                    build=float(self.shape[0]) if self.shape else 0.0,
                    habit=f"lean {h['lean_deg']:+.0f}°, head {h['head_deg']:+.0f}°, arms out {h['carry_deg']:+.0f}°, "
                          f"swing ×{h['swing_gain']:.2f}, tempo ×{h['tempo']:.2f}",
                    look={k: list(v) for k, v in self.look.items()})


def neutral_habit():
    return dict(lean_deg=0.0, head_deg=0.0, carry_deg=0.0, swing_gain=1.0, tempo=1.0)


def make(idx, seed=0, n_pc=8, pc_scale=1.3, strength="strong"):
    """strength="subtle": milder style clauses and habits at half amplitude (body and look unchanged)."""
    r = _rng(seed, idx, "body")
    shape = np.zeros(128)
    # Leading PCs carry most of the variation (PC0 is mostly stature); damp the later ones.
    shape[:n_pc] = r.normal(0, pc_scale, n_pc) * np.linspace(1.0, 0.5, n_pc)
    shape[:n_pc] = np.clip(shape[:n_pc], -2.5, 2.5)
    bones = {k: float(np.clip(r.normal(1.0, 0.045), 0.9, 1.1)) for k in BONE_GROUPS}
    r = _rng(seed, idx, "habit")
    habit = dict(lean_deg=float(r.uniform(-4, 10)), head_deg=float(r.uniform(-8, 12)), carry_deg=float(r.uniform(-4, 12)),
                 swing_gain=float(r.uniform(0.75, 1.3)), tempo=float(r.uniform(0.88, 1.12)))
    if strength == "subtle":
        k = 0.5
        habit = dict(lean_deg=habit["lean_deg"] * k, head_deg=habit["head_deg"] * k, carry_deg=habit["carry_deg"] * k,
                     swing_gain=1 + (habit["swing_gain"] - 1) * k, tempo=1 + (habit["tempo"] - 1) * k)
    r = _rng(seed, idx, "look")
    look = dict(shirt=SHIRTS[int(r.integers(len(SHIRTS)))], trousers=TROUSERS[int(r.integers(len(TROUSERS)))],
                skin=SKINS[int(r.integers(len(SKINS)))], hair=HAIR[int(r.integers(len(HAIR)))], shoes=(40, 40, 40))
    bank = SUBTLE_STYLES if strength == "subtle" else STYLES
    order = _rng(seed, 0, "style-order").permutation(len(bank))
    return Persona(pid=idx, name=NAMES[idx % len(NAMES)], shape=[float(v) for v in shape], bones=bones,
                   style=bank[order[idx % len(bank)]], habit=habit, look={k: list(v) for k, v in look.items()})


def roster(n=16, seed=0, strength="strong"):
    assert n <= len(NAMES), f"at most {len(NAMES)} personas"
    return [make(i, seed, strength=strength) for i in range(n)]


def save(path, people):
    json.dump([asdict(p) for p in people], open(path, "w"), indent=1)


def load(path):
    return [Persona(**d) for d in json.load(open(path))]
