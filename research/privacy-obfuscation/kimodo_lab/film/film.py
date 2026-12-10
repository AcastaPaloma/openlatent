"""The Kimodo Identity Lab explainer: nine experiments as one continuous 3D shot list (Blender 5, EEVEE).

Every shot sits on its own spot of one dark stage; the camera glides inside a shot and whip-pans to the next.
Actors are real Kimodo motions on SOMA-X bodies, baked by kimodo_lab.film.bake into point caches.

    Blender -b --factory-startup --python film.py -- <cache_dir> <out_dir> stills [frames...]   (half-res previews)
    Blender -b --factory-startup --python film.py -- <cache_dir> <out_dir> anim                  (resumable JPEG frames)
"""

import json
import math
import os
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
CACHE, OUT, MODE = argv[0], argv[1], argv[2]
FPS, TRANS, SPACING = 30, 0.8, 18.0
HUD_D = 0.4  # HUD text sits this far in front of the lens (designed in units of 1 m)
ACTORS = {a["name"]: a for a in json.load(open(os.path.join(CACHE, "actors.json")))}


def lin(c):
    return tuple(((x / 255) / 12.92 if x / 255 <= 0.04045 else ((x / 255 + 0.055) / 1.055) ** 2.4) for x in c)


ACCENT, RED, WHITE, GREY = lin((205, 255, 64)), lin((255, 96, 80)), lin((245, 245, 242)), lin((150, 150, 150))
BG = lin((9, 9, 11))

# --------------------------------------------------------------------------------------------------- shot list
SHOTS = [
    dict(key="title", dur=5.0, tag="OPENLATENT  ·  KIMODO IDENTITY LAB", head="Hide who.\nKeep what.",
         facts=[("9", "experiments on synthetic people")]),
    dict(key="people", dur=7.5, tag="01  SYNTHETIC PEOPLE", head="People with a\nknown identity",
         facts=[("24", "people, animated by Kimodo"), ("4", "traits: body · style · habit · look")]),
    dict(key="control", dur=6.5, tag="02  CONTROL", head="Every trait\nswitched off",
         facts=[("3%", "identified  (chance 6%)"), ("0", "hidden giveaways")]),
    dict(key="cues", dur=8.0, tag="03  WHAT GIVES YOU AWAY", head="Stick figures hide\nlooks, not movement",
         facts=[("55% → 5%", "body shape  ·  stick → standardised stick"),
                ("42% → 42%", "movement style survives every stick figure")]),
    dict(key="calib", dur=6.5, tag="04  CALIBRATION", head="Tuned to leak like\nreal footage",
         facts=[("79 | 79", "stick figure privacy  ·  synthetic | KTH"),
                ("89 | 89", "standardised stick  ·  synthetic | KTH")]),
    dict(key="pin", dur=6.5, tag="05  A BETTER STICK FIGURE?", head="Pin it in place",
         facts=[("52 → 83", "privacy on synthetic people"), ("No gain", "on real KTH footage", RED)]),
    dict(key="resynth", dur=7.5, tag="06  KIMODO AS THE DISGUISE", head="Keep the path.\nRe-perform the rest.",
         facts=[("6–10%", "identified  ·  chance level"), ("85–89%", "action still recognised"),
                ("40–51%", "identified if the hands are kept too", RED)]),
    dict(key="background", dur=7.0, tag="07  THE BACKGROUND TEST", head="Black out\nthe person",
         facts=[("79–90", "privacy  ·  synthetic, shared rooms"), ("14", "privacy  ·  real KTH, own rooms", RED)]),
    dict(key="open", dur=7.5, tag="08  FORTY MOVEMENTS", head="Cartwheels,\npush-ups, salsa",
         facts=[("97% → 16%", "identified  ·  3D standardised body, action kept"),
                ("79% → 43%", "action  ·  KTH-tuned 2D stick breaks", RED)]),
    dict(key="learned", dur=7.5, tag="09  LEARNED BLURRING", head="It depends on\nthe activity",
         facts=[("86 · 76%", "6 actions  ·  learned blur wins  (privacy · action)"),
                ("65 · 72%", "40 movements  ·  plain stick beats it  (70 · 42%)")]),
    dict(key="outro", dur=6.0, tag="WHAT KIMODO TAUGHT US", head="How you move is\nthe hardest thing\nto hide.",
         facts=[]),
]
t = 0.0
for i, s in enumerate(SHOTS):
    s["i"], s["t0"], s["t1"] = i, t, t + s["dur"]
    s["O"] = np.array([i * SPACING, 0.0, 0.0])
    t += s["dur"]
TOTAL = t
F = lambda sec: int(round(sec * FPS)) + 1

# --------------------------------------------------------------------------------------------------- scene setup
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "BLENDER_EEVEE"
sc.render.fps = FPS
sc.frame_start, sc.frame_end = 1, F(TOTAL) - 1
sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
ee = sc.eevee
ee.taa_render_samples = 48
for k, v in (("use_raytracing", True), ("use_shadows", True), ("use_fast_gi", True)):
    if hasattr(ee, k):
        setattr(ee, k, v)
sc.render.use_motion_blur = True
sc.render.motion_blur_shutter = 0.6
for k, v in (("motion_blur_max", 512), ("motion_blur_steps", 3)):
    if hasattr(ee, k):
        setattr(ee, k, v)
for vt in ("Standard",):
    try:
        sc.view_settings.view_transform = vt
    except TypeError:
        pass
try:
    sc.view_settings.look = "Medium High Contrast"
except TypeError:
    pass
world = bpy.data.worlds.new("w")
sc.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (*BG, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
coll = sc.collection

FONT_B = bpy.data.fonts.load("/System/Library/Fonts/Avenir Next.ttc")       # Avenir Next Bold
FONT_R = bpy.data.fonts.load("/System/Library/Fonts/HelveticaNeue.ttc")     # Helvetica Neue Regular
FONT_ARROW = bpy.data.fonts.load("/Library/Fonts/Arial Unicode.ttf")         # has U+2192; used through the bold slot


def link(ob):
    coll.objects.link(ob)
    return ob


def principled(name, color, rough=0.5, metal=0.0, emit=None, emit_s=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if emit is not None:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = emit_s
    return m


def emissive(name, color, strength=1.0, alpha=True):
    """Emission mixed with transparency; returns (material, fac socket) so the alpha can be keyframed."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs[0].default_value = (*color, 1)
    em.inputs[1].default_value = strength
    if not alpha:
        nt.links.new(em.outputs[0], out.inputs[0])
        return m, None
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    return m, mix.inputs[0]


def key_vis(ob, f_on, f_off):
    for f, hide in ((1, True), (f_on, False), (f_off, True)):
        ob.hide_render = hide
        ob.keyframe_insert("hide_render", frame=max(1, f))
        ob.hide_viewport = hide
        ob.keyframe_insert("hide_viewport", frame=max(1, f))


# floor: one dark glossy stage
bpy.ops.mesh.primitive_plane_add(size=1)
floor = bpy.context.active_object
floor.scale = (TOTAL * 0 + len(SHOTS) * SPACING + 80, 60, 1)
floor.location = (len(SHOTS) * SPACING / 2 - 20, 10, 0)
floor.data.materials.append(principled("floor", lin((14, 14, 16)), rough=0.22))

# --------------------------------------------------------------------------------------------------- actors
MATS = {}


def look_mats(look, tag):
    regions = ("shirt", "trousers", "skin", "hair", "shoes")
    out = []
    for r in regions:
        c = np.array(look[r], float)
        g = c.mean()
        c = g + (c - g) * 0.8  # slightly desaturated: minimal palette
        out.append(principled(f"{tag}_{r}", lin(c), rough=0.6 if r != "skin" else 0.5))
    return out


def clay(name, rgb, rough=0.55):
    if name not in MATS:
        MATS[name] = principled(name, lin(rgb), rough=rough)
    return MATS[name]


def actor(name, kind, shot, loc, rot=0.0, mat="look", lead=TRANS, remesh=False):
    a = ACTORS[name]
    suffix = "" if kind == "mesh" else f"_{kind}"
    if kind == "mesh":
        d = np.load(os.path.join(CACHE, f"{name}_mesh.npz"))
        v0, faces = d["v0"], d["faces"]
    else:
        d = json.load(open(os.path.join(CACHE, f"{name}_{kind}.json")))
        v0, faces = np.array(d["v0"]), d["faces"]
    me = bpy.data.meshes.new(name + suffix)
    me.from_pydata(v0.tolist(), [], [list(map(int, f)) for f in faces])
    me.update()
    ob = link(bpy.data.objects.new(name + suffix + f"_{shot['key']}", me))
    ob.location = tuple(shot["O"] + np.array(loc))
    ob.rotation_euler = (0, 0, math.radians(rot))
    if kind == "mesh":
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        if mat == "look":
            for m in look_mats(a["look"], name):
                me.materials.append(m)
            me.polygons.foreach_set("material_index", d["region"].astype(int).tolist())
        elif mat == "grey":
            me.materials.append(clay("clay_grey", (170, 170, 172)))
        elif mat == "black":
            me.materials.append(clay("clay_black", (6, 6, 7), rough=0.35))
        elif mat == "voxel":
            me.materials.append(clay("clay_voxel", (196, 214, 150), rough=0.45))
    else:
        col = ACCENT if (kind == "canon" or mat == "accent") else WHITE
        m, _ = emissive(f"stick_{kind}_{mat}", col, 2.2 if col is WHITE else 1.6, alpha=False)
        me.materials.append(m)
    mc = ob.modifiers.new("cache", "MESH_CACHE")
    mc.cache_format = "PC2"
    mc.filepath = os.path.join(CACHE, f"{name}{suffix}.pc2")
    f0 = F(shot["t0"] - lead)
    mc.frame_start = f0
    if remesh:
        r = ob.modifiers.new("vox", "REMESH")
        r.mode = "BLOCKS"
        r.octree_depth = 6
        r.scale = 0.9
        r.use_remove_disconnected = False
    key_vis(ob, f0, F(shot["t1"]) + 2)
    return ob


def lights(shot, center, warm=1.0, rim=ACCENT):
    O = shot["O"]
    c = O + np.array(center)
    L = bpy.data.lights.new(f"key_{shot['key']}", "AREA")
    L.shape, L.size, L.energy = "DISK", 4.0, 900 * warm
    ob = link(bpy.data.objects.new(L.name, L))
    ob.location = tuple(c + np.array([-1.5, -2.5, 4.0]))
    ob.rotation_euler = (math.radians(35), 0, math.radians(-30))
    R = bpy.data.lights.new(f"rim_{shot['key']}", "AREA")
    R.shape, R.size, R.energy, R.color = "DISK", 2.5, 500, rim
    ob2 = link(bpy.data.objects.new(R.name, R))
    ob2.location = tuple(c + np.array([2.0, 3.5, 2.6]))
    ob2.rotation_euler = (math.radians(-60), 0, math.radians(150))
    for o in (ob, ob2):
        key_vis(o, F(shot["t0"] - TRANS) - 2, F(shot["t1"]) + 2)


def panel(shot, loc, size, color, rough=0.8):
    bpy.ops.mesh.primitive_plane_add(size=1)
    ob = bpy.context.active_object
    ob.scale = (size[0], size[1], 1)
    ob.location = tuple(shot["O"] + np.array(loc))
    ob.rotation_euler = (math.radians(90), 0, 0)
    ob.data.materials.append(principled(f"panel_{shot['key']}_{loc[0]:.1f}", color, rough=rough))
    key_vis(ob, F(shot["t0"] - TRANS) - 2, F(shot["t1"]) + 2)
    return ob


S = {s["key"]: s for s in SHOTS}
# 00 title
actor("hero", "mesh", S["title"], (0.95, 0.0, 0), lead=0.0)
lights(S["title"], (0.9, 0, 1))
# 01 people / 02 control: a diagonal line-up receding to the right
for k in range(6):
    p = (0.55 + 0.7 * k, 0.95 * k, 0)
    actor(f"line{k}", "mesh", S["people"], p)
    actor(f"ctrl{k}", "mesh", S["control"], p, mat="grey")
lights(S["people"], (2.2, 2.4, 1))
lights(S["control"], (2.2, 2.4, 1), rim=WHITE)
# 03 cues: person -> stick -> standardised stick
actor("cue", "mesh", S["cues"], (0.55, 0.0, 0))
actor("cue", "stick", S["cues"], (1.35, 1.3, 0))
actor("cue", "canon", S["cues"], (2.15, 2.6, 0))
lights(S["cues"], (1.4, 1.3, 1))
# 04 calibration: two stick figures, a hairline between them
actor("cal0", "stick", S["calib"], (0.6, 0.2, 0))
actor("cal1", "stick", S["calib"], (1.9, 0.6, 0), mat="accent")
lights(S["calib"], (1.2, 0.4, 1), rim=WHITE)
# 05 pin: the standardised stick on a glowing floor ring
actor("pin", "canon", S["pin"], (1.0, 0.0, 0))
bpy.ops.mesh.primitive_torus_add(major_radius=0.42, minor_radius=0.008, major_segments=96, minor_segments=8)
ring = bpy.context.active_object
ring.location = tuple(S["pin"]["O"] + np.array([1.0, 0.0, 0.01]))
ring.data.materials.append(emissive("ring", ACCENT, 3.0, alpha=False)[0])
key_vis(ring, F(S["pin"]["t0"] - TRANS) - 2, F(S["pin"]["t1"]) + 2)
lights(S["pin"], (1.0, 0, 1))
# 06 re-synthesis: original walker (front lane) and Kimodo's re-performance (back lane) along a drawn path
for name, lane, mat in (("rs_src", 1.6, "look"), ("rs_new", 2.8, "grey")):
    pts = np.array(ACTORS[name]["root"])
    rot = -math.degrees(math.atan2(pts[-1, 1] - pts[0, 1], pts[-1, 0] - pts[0, 0]))  # overall heading -> +x
    actor(name, "mesh", S["resynth"], (1.0, lane, 0), rot=rot, mat=mat, lead=0.0)
    cu = bpy.data.curves.new(f"path_{name}", "CURVE")
    cu.dimensions = "3D"
    sp = cu.splines.new("POLY")
    pts = pts[::3]
    sp.points.add(len(pts) - 1)
    for p, q in zip(sp.points, pts):
        p.co = (q[0], q[1], 0.006, 1)
    cu.bevel_depth = 0.01
    cu.use_fill_caps = True
    ob = link(bpy.data.objects.new(f"path_{name}", cu))
    ob.location = tuple(S["resynth"]["O"] + np.array([1.0, lane, 0]))
    ob.rotation_euler = (0, 0, math.radians(rot))
    cu.materials.append(emissive(f"path_{name}", ACCENT if mat == "grey" else WHITE, 2.0, alpha=False)[0])
    f0, f1 = F(S["resynth"]["t0"]), F(S["resynth"]["t1"])
    for k in range(0, 256, 8):
        e = min(1.0, k / 255)
        cu.bevel_factor_end, cu.bevel_factor_start = e, max(0.0, e - 0.14)
        cu.keyframe_insert("bevel_factor_end", frame=f0 + k)
        cu.keyframe_insert("bevel_factor_start", frame=f0 + k)
    key_vis(ob, f0 - 22, f1 + 2)
lights(S["resynth"], (2.5, 2.2, 1), warm=1.3)
S["resynth_b"] = dict(S["resynth"], key="resynth_b")
lights(S["resynth_b"], (8.5, 2.2, 1), warm=1.3)
# 07 background test: blacked-out people, three in shared grey rooms then three in their own coloured rooms
rooms = [(30, 30, 33)] * 3 + [(40, 92, 96), (150, 74, 52), (104, 112, 52)]
for k, col in enumerate(rooms):
    x = 1.7 + 2.0 * k + (0.6 if k >= 3 else 0.0)
    panel(S["background"], (x, 1.3, 1.25), (1.8, 2.5), lin(col))
    actor(f"bg{k % 3}", "mesh", S["background"], (x, 0.35, 0), mat="black")
lights(S["background"], (6.6, 0.6, 1), warm=1.4, rim=WHITE)
# 08 forty movements
for k, p in enumerate([(1.1, 0.2, 0), (2.6, 1.0, 0), (4.0, 0.2, 0)]):
    actor(f"open{k}", "mesh", S["open"], p)
lights(S["open"], (2.4, 0.5, 1), warm=1.3)
# 09 learned blurring: a voxel body (blur + downsample) next to the plain stick figure
actor("bdq", "mesh", S["learned"], (0.75, 0.0, 0), mat="voxel", remesh=True)
actor("bdq", "stick", S["learned"], (2.15, 0.7, 0))
lights(S["learned"], (1.4, 0.4, 1))
# 10 outro: walking away into the dark
actor("outro", "mesh", S["outro"], (0.9, -0.6, 0), mat="look", lead=0.0)
lights(S["outro"], (0.9, 1.5, 1), rim=ACCENT)

# --------------------------------------------------------------------------------------------------- camera
cam_data = bpy.data.cameras.new("cam")
cam_data.lens = 40
cam = link(bpy.data.objects.new("cam", cam_data))
sc.camera = cam
tgt = link(bpy.data.objects.new("tgt", None))
tc = cam.constraints.new("TRACK_TO")
tc.target, tc.track_axis, tc.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"

# per shot: camera (A -> B) and look-at target (A -> B), relative to the shot origin
MOVES = {
    "title":      ((-0.3, -5.4, 0.6), (0.0, -4.3, 1.0), (-0.1, 0, 1.0), (0.1, 0, 1.0)),
    "people":     ((-1.6, -4.6, 1.2), (0.6, -4.2, 1.6), (0.6, 1.2, 0.95), (1.7, 2.2, 0.95)),
    "control":    ((0.8, -4.4, 1.7), (-0.6, -4.8, 1.3), (1.6, 2.0, 0.95), (0.8, 1.4, 0.95)),
    "cues":       ((-1.2, -4.2, 1.1), (0.6, -3.6, 1.4), (0.3, 1.0, 0.95), (1.2, 2.2, 0.95)),
    "calib":      ((-0.6, -4.0, 1.5), (0.2, -3.6, 1.1), (0.6, 0.4, 0.95), (0.9, 0.4, 0.95)),
    "pin":        ((-0.8, -3.6, 2.8), (-0.3, -4.8, 1.35), (0.3, 0, 0.7), (0.4, 0, 1.1)),
    "resynth":    ((-0.4, -4.4, 1.9), (9.2, -4.6, 2.0), (0.6, 2.0, 0.85), (10.2, 2.0, 0.85)),
    "background": ((-0.2, -4.6, 1.3), (9.4, -4.6, 1.4), (0.7, 0.8, 1.05), (10.4, 0.8, 1.05)),
    "open":       ((0.4, -5.8, 2.0), (2.8, -5.6, 1.1), (1.6, 0.5, 0.8), (2.0, 0.5, 0.85)),
    "learned":    ((-0.4, -4.4, 1.0), (0.4, -3.6, 1.5), (0.6, 0.3, 0.95), (1.0, 0.4, 0.95)),
    "outro":      ((0.2, -3.6, 0.8), (0.1, -4.4, 1.9), (0.0, 1.5, 1.0), (0.2, 3.5, 0.9)),
}
# camera path, computed per frame: a slow eased drift inside each shot, a whip-pan (smootherstep) between shots.
# (Blender's auto handles overshoot after a 40 m whip, so the curve is sampled here and keyed linearly.)
def ease(u):
    return 0.5 - 0.5 * math.cos(math.pi * min(max(u, 0.0), 1.0))


def whip(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (u * (6 * u - 15) + 10)


POSES = []
for s in SHOTS:
    ca, cb, ta, tb = (s["O"] + np.array(v) for v in MOVES[s["key"]])
    POSES.append((ca, cb, ta, tb))
for f in range(sc.frame_start, sc.frame_end + 1):
    t = (f - 1) / FPS
    i = max(k for k, s in enumerate(SHOTS) if s["t0"] <= t + 1e-9) if t >= 0 else 0
    s = SHOTS[i]
    ca, cb, ta, tb = POSES[i]
    if t <= s["t1"] - TRANS or i == len(SHOTS) - 1:
        u = ease((t - s["t0"]) / (s["t1"] - TRANS - s["t0"]))
        c, g = ca + (cb - ca) * u, ta + (tb - ta) * u
    else:
        na, _, nta, _ = POSES[i + 1]
        u = whip((t - (s["t1"] - TRANS)) / TRANS)
        c, g = cb + (na - cb) * u, tb + (nta - tb) * u
    cam.location, tgt.location = tuple(c), tuple(g)
    cam.keyframe_insert("location", frame=f)
    tgt.keyframe_insert("location", frame=f)
for ob in (cam, tgt):
    ad = ob.animation_data
    fcs = []
    try:
        fcs = list(ad.action.fcurves)
    except AttributeError:  # layered actions (Blender 4.4+)
        for layer in ad.action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    fcs += list(bag.fcurves)
    for fc in fcs:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"

# --------------------------------------------------------------------------------------------------- HUD
bpy.ops.mesh.primitive_plane_add(size=1)
vig = bpy.context.active_object
vig.parent = cam
vig.location = (0, 0, -0.6)
w = 0.6 * 36 / cam_data.lens
vig.scale = (w * 1.02, w * 9 / 16 * 1.02, 1)
vm = bpy.data.materials.new("vignette")
vm.use_nodes = True
nt = vm.node_tree
for n in list(nt.nodes):
    nt.nodes.remove(n)
o = nt.nodes.new("ShaderNodeOutputMaterial")
tc_ = nt.nodes.new("ShaderNodeTexCoord")
sep = nt.nodes.new("ShaderNodeVectorMath")
sep.operation = "SUBTRACT"
sep.inputs[1].default_value = (0.5, 0.5, 0)
scl = nt.nodes.new("ShaderNodeVectorMath")
scl.operation = "MULTIPLY"
scl.inputs[1].default_value = (1.0, 0.62, 0)
ln = nt.nodes.new("ShaderNodeVectorMath")
ln.operation = "LENGTH"
mr = nt.nodes.new("ShaderNodeMapRange")
mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.32, 0.62
mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 0.0, 0.75
em = nt.nodes.new("ShaderNodeEmission")
em.inputs[0].default_value = (0, 0, 0, 1)
tr = nt.nodes.new("ShaderNodeBsdfTransparent")
mx = nt.nodes.new("ShaderNodeMixShader")
nt.links.new(tc_.outputs["UV"], sep.inputs[0])
nt.links.new(sep.outputs[0], scl.inputs[0])
nt.links.new(scl.outputs[0], ln.inputs[0])
nt.links.new(ln.outputs["Value"], mr.inputs["Value"])
nt.links.new(mr.outputs["Result"], mx.inputs[0])
nt.links.new(tr.outputs[0], mx.inputs[1])
nt.links.new(em.outputs[0], mx.inputs[2])
nt.links.new(mx.outputs[0], o.inputs[0])
vig.data.materials.append(vm)
vig.visible_shadow = False

HALF_W = 18 / cam_data.lens  # half the view width at 1 m


def hud(body, size, font, color, x, y, f_in, f_out, strength=1.0, name="t"):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body, cu.font, cu.size = body, font, size * HUD_D
    cu.align_x, cu.align_y = "LEFT", "TOP"
    cu.space_line = 0.92
    if "→" in body:
        cu.font_bold = FONT_ARROW
        for k, ch in enumerate(body):
            cu.body_format[k].use_bold = ch == "→"
    ob = link(bpy.data.objects.new(name, cu))
    ob.parent = cam
    ob.visible_shadow = False
    m, fac = emissive(f"m_{name}", color, strength)
    cu.materials.append(m)
    for f, a, dy in ((f_in, 0.0, -0.006), (f_in + 9, 1.0, 0.0), (f_out - 8, 1.0, 0.0), (f_out, 0.0, 0.004)):
        fac.default_value = a
        fac.keyframe_insert("default_value", frame=f)
        ob.location = (x * HUD_D, (y + dy) * HUD_D, -HUD_D)
        ob.keyframe_insert("location", frame=f)
    key_vis(ob, f_in - 1, f_out + 1)
    return ob


X0 = -HALF_W + 0.06
for s in SHOTS:
    f_in, f_out = F(s["t0"] + 0.35), F(s["t1"] - TRANS - 0.05)
    if s is SHOTS[-1]:
        f_out = sc.frame_end + 9  # the closing line stays to the last frame
    big = s["key"] in ("title", "outro")
    y = 0.135
    hud(s["tag"], 0.0118, FONT_R, ACCENT if s["key"] != "outro" else GREY, X0, y, f_in, f_out, name=f"tag_{s['key']}")
    y -= 0.028
    hs = 0.046 if big else 0.03
    hud(s["head"], hs, FONT_B, WHITE, X0, y, f_in + 4, f_out, name=f"head_{s['key']}")
    y -= hs * 1.02 * (s["head"].count("\n") + 1) + 0.028
    for k, fact in enumerate(s["facts"]):
        val, cap = fact[0], fact[1]
        col = fact[2] if len(fact) > 2 else ACCENT
        d = 10 + 14 * k
        hud(val, 0.036, FONT_B, col, X0, y, f_in + d, f_out, name=f"val_{s['key']}_{k}")
        hud(cap, 0.0128, FONT_R, lin((200, 200, 196)), X0, y - 0.04, f_in + d + 3, f_out, name=f"cap_{s['key']}_{k}")
        y -= 0.072
# running step counter, bottom right
for s in SHOTS[1:-1]:
    hud(f"{s['i']:02d} / 09", 0.0095, FONT_R, GREY, HALF_W - 0.115, -0.165, F(s["t0"] + 0.35),
        F(s["t1"] - TRANS - 0.05), name=f"step_{s['key']}")

# --------------------------------------------------------------------------------------------------- render
os.makedirs(OUT, exist_ok=True)
if MODE in ("stills", "stillsfull"):
    if MODE == "stills":
        sc.render.resolution_percentage = 50
        ee.taa_render_samples = 16
    sc.render.image_settings.file_format = "JPEG"
    frames = [int(f) for f in argv[3:]] or [F(s["t1"] - TRANS - 0.6) for s in SHOTS]
    for f in frames:
        sc.frame_set(f)
        sc.render.filepath = os.path.join(OUT, f"still_{f:04d}.jpg")
        bpy.ops.render.render(write_still=True)
        print("STILL", f, flush=True)
elif MODE == "anim":
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 94
    sc.render.use_overwrite = False
    sc.render.use_placeholder = True
    sc.render.filepath = os.path.join(OUT, "f_")
    if len(argv) > 4:
        sc.frame_start, sc.frame_end = int(argv[3]), int(argv[4])
    bpy.ops.render.render(animation=True)
elif MODE == "save":
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "film.blend"))
print("FRAMES", sc.frame_end, "TOTAL_S", TOTAL, flush=True)
