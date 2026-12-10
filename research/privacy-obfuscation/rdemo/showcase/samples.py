"""Build the showcase's sample clips: short, varied videos of people that are easy to recognise raw.

    python -m rdemo.showcase.samples <samples_dir> [--only pixabay,kth,synthetic]

Three sources, written to <samples_dir>/<id>.mp4 plus manifest.json (title, action as a human would name it,
source and credit):
    pixabay    stock footage via the Pixabay API (Content License: free to use; the API asks that results show where
               they come from, so every clip keeps its author and page link). Key from $PIXABAY_KEY or
               ~/rdemo_local/pixabay.key, never from the repo. Clips are fetched by id (picked by looking at search
               results), API responses cached for 24 h as the terms require.
    kth        held-out KTH people (person01, test split), from the clips cut for the demo (~/rdemo_local/clips)
    synthetic  Kimodo people rendered by rdemo.scenes from the generated persona motions (~/rdemo_local/gen)
"""

import argparse
import json
import os
import subprocess
import time
import urllib.parse
import urllib.request

L = os.path.expanduser(os.environ.get("RDEMO_LOCAL", "~/rdemo_local"))
UA = {"User-Agent": "rdemo-showcase/1.0"}  # Pixabay refuses Python's default client name
SECONDS = 10.0

# id, title, action a person would name, start offset (s); picked from search results for whole, visible people
PIXABAY = [
    (65654, "Boxer at a punching bag", "boxing", 2.0),
    (140828, "Man walking toward the camera", "walking", 2.0),
    (149611, "Hiker walking past", "walking", 0.0),
    (215946, "Woman jogging in a park", "jogging", 0.0),
    (120450, "Road runners", "running", 4.0),
    (25208, "Two men walking down a street", "walking", 0.0),
    (116433, "Woman dancing", "dancing", 4.0),
    (349490, "Tai chi group", "tai chi", 2.0),
    (275506, "Skateboarder", "skateboarding", 2.0),
]
KTH = [("person01_boxing_d3", "KTH: boxing", "boxing"), ("person01_walking_d4", "KTH: walking indoors", "walking")]
# (id, title, members [(pid, action, take, heading, offset)], camera kind)
SYNTH = [
    ("syn_pair", "Synthetic: two people", [(3, "handwaving", 4, 70.0, (-0.8, 0.0)), (9, "boxing", 5, 110.0, (0.8, 0.0))], "random"),
    ("syn_runner", "Synthetic: runner from above", [(12, "running", 4, 0.0, (0.0, 0.0))], "novel"),
]


def _key():
    k = os.environ.get("PIXABAY_KEY") or open(os.path.join(L, "pixabay.key")).read().strip()
    return k


def _get(url, timeout=60):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def _trim(src, dst, start, seconds):
    """Re-encode [start, start+seconds) at <=1280 wide, 25 fps, H.264 (keyframe-exact cut, plays everywhere)."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-i", src, "-t", str(seconds), "-an",
                    "-vf", "scale='min(1280,iw)':-2,fps=25", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    "-movflags", "+faststart", dst], check=True)


def pixabay(out):
    cache = os.path.join(L, "showcase", "pixabay_cache")
    os.makedirs(cache, exist_ok=True)
    rows = []
    for vid, title, action, start in PIXABAY:
        f = os.path.join(cache, f"id_{vid}.json")
        if not (os.path.exists(f) and time.time() - os.path.getmtime(f) < 86400):
            q = urllib.parse.urlencode(dict(key=_key(), id=vid))
            open(f, "wb").write(_get(f"https://pixabay.com/api/videos/?{q}"))
        h = json.load(open(f))["hits"][0]
        sid = f"px_{vid}"
        dst = os.path.join(out, sid + ".mp4")
        if not os.path.exists(dst):
            raw = os.path.join(cache, f"{vid}_small.mp4")
            if not os.path.exists(raw):
                open(raw, "wb").write(_get(h["videos"]["small"]["url"], timeout=300))
            _trim(raw, dst, start, SECONDS)
        rows.append(dict(id=sid, file=sid + ".mp4", title=title, action=action, source="Pixabay",
                         credit=h["user"], url=h["pageURL"], license="Pixabay Content License"))
        print(f"{sid}: {title} by {h['user']}", flush=True)
    return rows


def kth(out):
    rows = []
    for vid, title, action in KTH:
        sid = f"kth_{vid}"
        dst = os.path.join(out, sid + ".mp4")
        if not os.path.exists(dst):
            _trim(os.path.join(L, "clips", vid + ".mp4"), dst, 0.0, SECONDS)
        rows.append(dict(id=sid, file=sid + ".mp4", title=title, action=action, source="KTH",
                         credit="Schuldt, Laptev & Caputo (2004)", url="https://www.csc.kth.se/cvap/actions/",
                         license="research use"))
        print(f"{sid}: {title}", flush=True)
    return rows


def synthetic(out):
    import numpy as np

    from kimodo_lab import personas as P

    from .. import scenes as SC
    from ..demo.pipeline import write_video
    SC.init_worker()
    people = {p.pid: p for p in P.load(os.path.join(L, "gen", "personas.json"))}
    rows = []
    for sid, title, members, kind in SYNTH:
        dst = os.path.join(out, sid + ".mp4")
        if not os.path.exists(dst):
            r = SC.rng_for("showcase", sid)
            mem = [dict(motion=os.path.join(L, "gen", "motions", "styled", f"{pid:02d}_{a}_{t}.npz"), persona=people[pid],
                        heading=h, offset=o) for pid, a, t, h, o in members]
            frames, _ = SC.render_scene(mem, SC.draw_camera(r, kind), SC.draw_room(r), H=360, W=480)
            write_video(dst, np.asarray(frames))
        rows.append(dict(id=sid, file=sid + ".mp4", title=title, action=" + ".join(m[1] for m in members),
                         source="Synthetic", credit="Kimodo people (this project)", url="", license="ours"))
        print(f"{sid}: {title}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--only", default="pixabay,kth,synthetic")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man_path = os.path.join(a.out, "manifest.json")
    old = {s["id"]: s for s in json.load(open(man_path))["samples"]} if os.path.exists(man_path) else {}
    rows = []
    for name in ("pixabay", "kth", "synthetic"):
        if name in a.only.split(","):
            rows += globals()[name](a.out)
    merged = {**old, **{r["id"]: r for r in rows}}
    order = [s for s in merged.values()]
    json.dump(dict(samples=order), open(man_path, "w"), indent=1)
    print(f"{len(order)} samples -> {man_path}")


if __name__ == "__main__":
    main()
