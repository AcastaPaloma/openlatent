"""Preflight for your own videos, run on the laptop before anything goes to a GPU VM. Standard library only.

    python3 check_videos.py <folder>                       check names, counts and (with ffprobe) that files decode
    python3 check_videos.py <folder> --solo                you filmed alone: the first name slot is the outfit
    python3 check_videos.py <takes> --split-seconds 4 --out <clips>
                                                           cut long takes into 4 s clips, then check the clips

Files are named <person>_<action>_<scene>_<take>.mp4 (README.md). Clips cut from one take keep the take's name plus
_c01, _c02..., so the harness keeps every clip of a take on the same side of the train/test split.

Exit code 0 when the folder is ready to upload, 1 when something must be fixed first.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

# Rough floors, grounded in the datasets already run (README.md, "How much to film"). They are guidance, not proofs.
MIN_SECRET_CLASSES = 10      # planner R4: below this, body shape and motion alone tell people apart (UTD-MHAD, 8 people)
MIN_RECORDINGS_PER_SECRET = 4  # a 25% test split then still leaves every person on both sides
MIN_CLIPS = 600              # KTH had 2,391 items; below ~600 the retrained attackers and the intervals get shaky
MIN_CLIPS_PER_ACTION = 60
MIN_SECONDS, MAX_SECONDS = 1.0, 15.0   # attackers read 16-frame clips; long takes are better cut with --split-seconds


def load_description(solo):
    return json.load(open(os.path.join(HERE, "description_solo.json" if solo else "description.json")))


def scan(folder, pattern):
    """(rows, mismatched): rows are the named groups of every media file whose relative path matches."""
    rx = re.compile(pattern)
    rows, mismatched = [], []
    for dirpath, dirnames, files in os.walk(folder):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for f in sorted(files):
            if f.startswith(".") or os.path.splitext(f)[1].lower() not in MEDIA_EXT:
                continue
            rel = os.path.relpath(os.path.join(dirpath, f), folder)
            m = rx.fullmatch(rel)
            if m:
                rows.append(dict(m.groupdict(), path=os.path.join(folder, rel), rel=rel))
            else:
                mismatched.append(rel)
    return rows, mismatched


def probe(path):
    """(seconds, width, height) or an error string; None when ffprobe is not installed."""
    if not shutil.which("ffprobe"):
        return None
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height:format=duration", "-of", "json", path], capture_output=True, text=True)
    if p.returncode:
        return (p.stderr.strip().splitlines() or ["unreadable"])[-1][:160]
    try:
        j = json.loads(p.stdout)
        s = j["streams"][0]
        return float(j["format"]["duration"]), int(s["width"]), int(s["height"])
    except (KeyError, IndexError, ValueError):
        return "no video stream"


def check(folder, desc, decode=True):
    """Every finding as (level, message), level in error / warn / ok, plus the counts behind them."""
    secret = next(t for t in desc["targets"] if t["role"] == "secret")
    word = "outfits" if secret["name"] == "outfit" else "people"
    rows, mismatched = scan(folder, desc["folder"]["pattern"])
    out = []
    if not rows:
        out.append(("error", f"No file in {folder} follows <{secret['column']}>_<action>_<scene>_<take>.mp4."
                             + (f" For example {mismatched[0]} does not." if mismatched else "")))
        return out, dict(rows=0)
    if mismatched:
        out.append(("warn", f"{len(mismatched)} file(s) do not follow the naming and would be left out: "
                            + ", ".join(mismatched[:4]) + (", ..." if len(mismatched) > 4 else "")))
    secret_col = secret["column"]
    by = {k: Counter(r[k] for r in rows) for k in (secret_col, "action", "scene")}
    recs = defaultdict(set)
    for r in rows:
        recs[r[secret_col]].add(r["recording"])
    n_sec, n_act = len(by[secret_col]), len(by["action"])

    if n_sec < 2:
        only = next(iter(by[secret_col]))
        fix = ("Film in more outfits." if secret["name"] == "outfit" else
               "Film more people, or film alone in several outfits and use --solo (README.md, 'Filming alone').")
        out.append(("error", f"Only one {secret['name']} value ({only}). With one class there is nothing to hide, "
                             f"so privacy cannot be measured. {fix}"))
    elif n_sec < MIN_SECRET_CLASSES:
        out.append(("warn", f"{n_sec} {word}. Fewer than {MIN_SECRET_CLASSES} are easy to tell apart from body shape "
                            "and motion alone (UTD-MHAD's 8 people were recognised under every disguise), so expect "
                            "low privacy scores. More helps."))
    else:
        out.append(("ok", f"{n_sec} {word}."))
    if n_act < 2:
        out.append(("error", f"Only one action ({next(iter(by['action']))}). The task needs at least two to tell apart."))
    else:
        out.append(("ok", f"{n_act} actions: {', '.join(sorted(by['action']))}."))
    thin = sorted(s for s, v in recs.items() if len(v) < MIN_RECORDINGS_PER_SECRET)
    if thin and n_sec >= 2:
        lvl = "error" if any(len(recs[s]) < 2 for s in thin) else "warn"
        out.append((lvl, f"{len(thin)} {word} have fewer than {MIN_RECORDINGS_PER_SECRET} takes ({', '.join(thin[:5])}"
                         f"{', ...' if len(thin) > 5 else ''}). Each needs takes on both sides of the train/test split; "
                         "fewer than 2 makes that impossible."))
    if len(rows) < MIN_CLIPS:
        out.append(("warn", f"{len(rows)} clips. Results get noisy below about {MIN_CLIPS} (KTH had 2,391). "
                            "Cutting takes into 3-4 s clips with --split-seconds multiplies the count."))
    else:
        out.append(("ok", f"{len(rows)} clips from {len({r['recording'] for r in rows})} takes."))
    small = sorted(a for a, c in by["action"].items() if c < MIN_CLIPS_PER_ACTION)
    if small and n_act >= 2:
        out.append(("warn", f"Few clips for {', '.join(small)} (under {MIN_CLIPS_PER_ACTION} each)."))
    missing = defaultdict(list)  # every person should do every action, or the action reveals who it is
    for s in by[secret_col]:
        done = {r["action"] for r in rows if r[secret_col] == s}
        for a in by["action"]:
            if a not in done:
                missing[s].append(a)
    if missing:
        ex = "; ".join(f"{s} lacks {', '.join(a)}" for s, a in list(missing.items())[:3])
        out.append(("warn", f"Not every {secret['name']} did every action ({ex}). Then the action itself hints at "
                            "who it is, which the harness counts against privacy."))
    if len(by["scene"]) == 1:
        out.append(("warn", "One scene only. Two or more let the harness test an attacker on a scene it never saw."))

    if decode:
        info = {r["rel"]: probe(r["path"]) for r in rows}
        if all(v is None for v in info.values()):
            out.append(("warn", "ffprobe is not installed, so files were not test-decoded (brew install ffmpeg)."))
        else:
            bad = [k for k, v in info.items() if isinstance(v, str)]
            short = [k for k, v in info.items() if isinstance(v, tuple) and v[0] < MIN_SECONDS]
            long_ = [k for k, v in info.items() if isinstance(v, tuple) and v[0] > MAX_SECONDS]
            tall = [k for k, v in info.items() if isinstance(v, tuple) and v[2] > v[1]]
            if bad:
                out.append(("error", f"{len(bad)} file(s) do not decode: " + ", ".join(f"{k} ({info[k]})" for k in bad[:3])))
            if short:
                out.append(("error", f"{len(short)} clip(s) shorter than {MIN_SECONDS:.0f} s: {', '.join(short[:3])}"))
            if long_:
                out.append(("warn", f"{len(long_)} take(s) longer than {MAX_SECONDS:.0f} s. Cut them with --split-seconds 4 "
                                    "so each clip holds one or two repetitions."))
            if tall:
                out.append(("warn", f"{len(tall)} file(s) are portrait. Landscape keeps the whole body at 112 px."))
            if not (bad or short):
                secs = sum(v[0] for v in info.values() if isinstance(v, tuple))
                out.append(("ok", f"Every file decodes ({secs / 60:.1f} minutes of footage)."))
    return out, dict(rows=len(rows), secrets=n_sec, actions=n_act, scenes=len(by["scene"]))


def split_takes(src, dst, seconds, pattern):
    """Cut every take into `seconds`-long clips named <take>_cNN.mp4; drops a tail shorter than half a clip."""
    if not shutil.which("ffmpeg"):
        sys.exit("Cutting needs ffmpeg (brew install ffmpeg).")
    rows, _ = scan(src, pattern)
    os.makedirs(dst, exist_ok=True)
    made = 0
    for r in rows:
        if re.search(r"_c[0-9]+\.[^.]+$", r["rel"]):
            continue  # already a clip
        info = probe(r["path"])
        if not isinstance(info, tuple):
            print(f"  skipped {r['rel']}: {info}")
            continue
        n = max(1, int(info[0] // seconds + (info[0] % seconds >= seconds / 2)))
        for i in range(n):
            out = os.path.join(dst, f"{r['recording']}_c{i + 1:02d}.mp4")
            if os.path.exists(out):
                continue
            # re-encoded for exact cuts; audio dropped; short side 480 keeps uploads small (ingest uses 112)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{i * seconds:.3f}", "-i", r["path"], "-t", f"{seconds:.3f}",
                            "-an", "-vf", "scale='if(gt(iw,ih),-2,480)':'if(gt(iw,ih),480,-2)'", "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", out], check=True)
            made += 1
    print(f"Cut {len(rows)} take(s) into {made} new clip(s) in {dst}.")


def next_steps(folder, desc, name, vm_dir, host):
    q = lambda s: "'" + s.replace("'", "'\\''") + "'"  # noqa: E731
    vm_desc = dict(desc, name=name, folder=dict(desc["folder"], root=vm_dir))
    path = os.path.join(folder, "description.vm.json")
    json.dump(vm_desc, open(path, "w"), indent=1)
    root = f"~/work/harness/{name}"
    repo = "~/openlatent/research/privacy-obfuscation"
    print(f"""
Next steps (wrote {path}, the setup with the VM's folder filled in):

 1. Upload (frames never come back; only scores and logs do):
      rsync -av --progress {q(folder.rstrip('/') + '/')} {host}:{vm_dir}/

 2a. Start it from the UI on this laptop:  python -m privharness ui
     Test a dataset -> pick the VM -> "A description file" -> paste description.vm.json -> name it {name}.

 2b. Or start it by hand on the VM, the same way the UI does (so the UI can follow it later):
      ssh {host}
      mkdir -p {root} && cp {vm_dir}/description.vm.json {root}/description.json
      tmux new -d -s ph_{name} "cd {repo} && export PYTHONUNBUFFERED=1 && \\
        ( python3 -m privharness ingest {root}/description.json {root} && \\
          python3 -m privharness search {root} --parallel 2 ) >> {root}/console.log 2>&1; echo \\$? > {root}/exit_code.txt"

 3. Read the verdict in the UI, or on the VM: cat {root}/report.md
""")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--solo", action="store_true", help="you filmed alone; the first name slot is the outfit")
    ap.add_argument("--split-seconds", type=float, help="cut takes into clips of this many seconds first")
    ap.add_argument("--out", help="where cut clips go (required with --split-seconds)")
    ap.add_argument("--no-decode", action="store_true", help="skip the ffprobe decode check")
    ap.add_argument("--name", default=None, help="test name on the VM (default own-videos or own-videos-solo)")
    ap.add_argument("--vm-dir", default="/home/ubuntu/data/own_videos", help="absolute folder for the videos on the VM")
    ap.add_argument("--host", default="ubuntu@<vm-address>", help="the VM, as user@address or an ssh-config name")
    a = ap.parse_args()
    desc = load_description(a.solo)
    folder = os.path.abspath(a.folder)
    if a.split_seconds:
        if not a.out:
            ap.error("--split-seconds needs --out <folder for the clips>")
        split_takes(folder, os.path.abspath(a.out), a.split_seconds, desc["folder"]["pattern"])
        folder = os.path.abspath(a.out)
    findings, counts = check(folder, desc, decode=not a.no_decode)
    mark = dict(error="x", warn="!", ok="+")
    for lvl, msg in findings:
        print(f" {mark[lvl]} {msg}")
    errors = [m for lvl, m in findings if lvl == "error"]
    if errors:
        print(f"\nNot ready: fix the {len(errors)} problem(s) marked x, then run this again.")
        return 1
    warns = sum(lvl == "warn" for lvl, _ in findings)
    print(f"\nReady to upload{f', with {warns} thing(s) worth weighing above' if warns else ''}.")
    next_steps(folder, desc, a.name or desc["name"], a.vm_dir.rstrip("/"), a.host)
    return 0


if __name__ == "__main__":
    sys.exit(main())
