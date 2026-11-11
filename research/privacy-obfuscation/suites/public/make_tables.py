"""Build the item tables (CSV) that the public-suite descriptions read, from the file names of a local copy of each
dataset. Standard library only; nothing is downloaded and no media are opened.

Why tables and not a folder regex: for these datasets the unit that must stay on one side of the split (a
"recording") is not a single file and not a contiguous part of the file name. Examples:
    NTU RGB+D  S001C002P003R002A013_rgb.avi: the three cameras film one performance at once, so the recording
               is S001P003R002A013 (camera removed from the middle of the name).
    Toyota     Cook.Cleandishes_p02_r00_v02_c03.mp4: clips are cut from one camera's long video, p02_v02_c03.
    ETRI       A001_P001_G001_C001.mp4: eight cameras film one performance, A001_P001_G001.
A regex can only capture contiguous text, so these columns are composed here. Paths are written relative to the
data root you pass; the description's "media_root" points at the same root (suites/public/data/<name>).

    python suites/public/make_tables.py ntu      <root> <out.csv> [--kind rgb|depth|ir] [--max-action 60]
                                                 [--setups 1-17] [--cameras 1,2,3]
    python suites/public/make_tables.py toyota   <root> <out.csv>
    python suites/public/make_tables.py etri     <root> <out.csv> [--cameras 2,6]
    python suites/public/make_tables.py cxr14    <root> <out.csv> --entries Data_Entry_2017_v2020.csv
                                                 --test-list test_list.txt [--patients 200 --min-images 20]

Every command prints how many files matched and how many were skipped, with examples of skipped names, so a
naming convention that differs from the one assumed here shows up at once instead of as an empty dataset.
"""

import argparse
import csv
import os
import re
import sys
from collections import Counter, defaultdict

# ---------------------------------------------------------------------------------------------------------------
# helpers


def walk(root, dirs=False):
    """Relative paths of every file (or directory, when dirs=True) under root, sorted."""
    out = []
    for dirpath, dirnames, files in os.walk(root, followlinks=True):
        for name in (dirnames if dirs else files):
            out.append(os.path.relpath(os.path.join(dirpath, name), root))
    return sorted(out)


def int_set(spec):
    """'1-17,20' -> {1, ..., 17, 20}; None -> None (no filter)."""
    if not spec:
        return None
    out = set()
    for part in str(spec).split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def write(rows, out, columns):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})


def summary(name, rows, skipped, keys):
    print(f"{name}: {len(rows)} rows")
    for k in keys:
        c = Counter(r[k] for r in rows if r.get(k) not in (None, ""))
        print(f"  {k}: {len(c)} values (min {min(c.values()) if c else 0}, max {max(c.values()) if c else 0} rows per value)")
    if skipped:
        print(f"  skipped {len(skipped)} names that do not match the expected convention, e.g. {skipped[:5]}")
    if not rows:
        sys.exit("no rows: check the data root and the naming convention (see the module docstring)")


# ---------------------------------------------------------------------------------------------------------------
# NTU RGB+D 60 / 120: SsssCcccPpppRrrrAaaa (setup, camera, performer, replication, action)
#   rgb    nturgb+d_rgb/S001C001P001R001A001_rgb.avi
#   ir     nturgb+d_ir/S001C001P001R001A001_ir.avi            (suffix assumed by analogy with _rgb; not verified)
#   depth  <dir>/S001C001P001R001A001/  a folder of frames     (masked depth: MDepth-00000001.png, 16-bit; run
#                                                               prep_ntu_depth.py first, it writes 8-bit frames)

NTU = re.compile(r"S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})")


def ntu(root, out, kind="rgb", max_action=None, setups=None, cameras=None):
    suffix = {"rgb": "_rgb.avi", "ir": "_ir.avi", "depth": ""}[kind]
    names = walk(root, dirs=(kind == "depth"))
    setups, cameras = int_set(setups), int_set(cameras)
    rows, skipped = [], []
    for rel in names:
        base = os.path.basename(rel)
        if suffix and not base.endswith(suffix):
            continue  # other modalities, readmes, skeleton files
        m = NTU.fullmatch(base[:-len(suffix)] if suffix else base)
        if not m:
            skipped.append(rel)
            continue
        s, c, p, r, a = (int(g) for g in m.groups())
        if (max_action and a > max_action) or (setups and s not in setups) or (cameras and c not in cameras):
            continue
        rows.append(dict(path=rel, setup=f"S{s:03d}", camera=f"C{c:03d}", performer=f"P{p:03d}",
                         replication=f"R{r:03d}", action=f"A{a:03d}",
                         performance=f"S{s:03d}P{p:03d}R{r:03d}A{a:03d}"))
    summary(f"ntu ({kind})", rows, skipped, ["performer", "action", "setup", "camera", "performance"])
    write(rows, out, ["path", "action", "performer", "setup", "camera", "replication", "performance"])
    return rows


# ---------------------------------------------------------------------------------------------------------------
# Toyota Smarthome (trimmed): <Activity>_p<subject>_r<rr>_v<vv>_c<camera>.mp4, e.g. Cook.Cleandishes_p02_r00_v02_c03.mp4
# Subject (p) and camera (c) are read this way by public loaders (YangDi666/UNIK data_gen/smarthome_gendata.py).
# The meaning of r and v is not documented publicly; we take v as the long source video and r as the clip index
# within it. One camera's long video (p_v_c) holds many activities, so making it the recording would leave the
# planner's cross_utility protocol with no test items (every held-out-activity clip shares a recording with a
# training clip). The recording is therefore one activity's clips within one camera's long video (p_v_c_activity):
# consecutive clips of one activity never straddle the split, and the session (p_v, all cameras) is a group, so
# the cross_session protocol measures identity on a day the attacker never saw.

TOYOTA = re.compile(r"(?P<action>[A-Za-z]+(?:\.[A-Za-z]+)?)_p(?P<p>\d+)_r(?P<r>\d+)_v(?P<v>\d+)_c(?P<c>\d+)\.mp4")


def toyota(root, out):
    rows, skipped = [], []
    for rel in walk(root):
        m = TOYOTA.fullmatch(os.path.basename(rel))
        if not m:
            if rel.lower().endswith(".mp4"):
                skipped.append(rel)
            continue
        p, v, c = int(m["p"]), int(m["v"]), int(m["c"])
        rows.append(dict(path=rel, action=m["action"], subject=f"p{p:02d}", camera=f"c{c:02d}", clip=m["r"],
                         session=f"p{p:02d}_v{v:02d}", video=f"p{p:02d}_v{v:02d}_c{c:02d}",
                         recording=f"p{p:02d}_v{v:02d}_c{c:02d}_{m['action']}"))
    summary("toyota", rows, skipped, ["subject", "action", "camera", "session", "recording"])
    write(rows, out, ["path", "action", "subject", "camera", "session", "video", "recording", "clip"])
    return rows


# ---------------------------------------------------------------------------------------------------------------
# ETRI-Activity3D: A<action>_P<subject>_G<group>_C<camera>.mp4 (A001_P001_G001_C001; the convention used by public
# loaders of the skeleton CSVs, assumed identical for the RGB videos). Subjects P001-P050 are the elderly
# (64-88 years) and P051-P100 young adults (20s): the paper's cross-age test sets are {3, 6, ..., 48} (elderly)
# and {51, 54, ..., 99} (adults). Cameras: four platforms, each at 70 cm and 120 cm (paper fig. 2: C1 70 cm, C2
# 120 cm on one platform), so even cameras are taken as the 120 cm ones (not verified beyond the figure).

ETRI = re.compile(r"A(\d{3})_P(\d{3})_G(\d{3})_C(\d{3})\.mp4", re.I)


def etri(root, out, cameras=None):
    cameras = int_set(cameras)
    rows, skipped = [], []
    for rel in walk(root):
        m = ETRI.fullmatch(os.path.basename(rel))
        if not m:
            if rel.lower().endswith(".mp4"):
                skipped.append(rel)
            continue
        a, p, g, c = (int(x) for x in m.groups())
        if cameras and c not in cameras:
            continue
        rows.append(dict(path=rel, action=f"A{a:03d}", subject=f"P{p:03d}", place=f"G{g:03d}", camera=f"C{c:03d}",
                         age_group="elderly" if p <= 50 else "young", performance=f"A{a:03d}_P{p:03d}_G{g:03d}"))
    summary("etri", rows, skipped, ["subject", "action", "age_group", "place", "camera", "performance"])
    write(rows, out, ["path", "action", "subject", "age_group", "place", "camera", "performance"])
    return rows


# ---------------------------------------------------------------------------------------------------------------
# NIH ChestX-ray14: images/<Image Index>.png and Data_Entry_2017(_v2020).csv with columns Image Index, Finding Labels
# ("|"-separated), Follow-up #, Patient ID, Patient Age, Patient Gender, View Position, ... The official
# test_list.txt is patient-disjoint from train_val_list.txt.

AGE_BANDS = [(0, 29, "00-29"), (30, 44, "30-44"), (45, 59, "45-59"), (60, 74, "60-74"), (75, 100, "75-100")]


def age_band(v):
    try:
        a = int(float(v))
    except (TypeError, ValueError):
        return ""
    return next((name for lo, hi, name in AGE_BANDS if lo <= a <= hi), "")  # > 100 are entry errors: unlabelled


def cxr14(root, out, entries, test_list, images_dir="images", patients=0, min_images=20):
    test = {line.strip() for line in open(test_list) if line.strip()}
    have = {os.path.basename(p) for p in walk(os.path.join(root, images_dir))} if os.path.isdir(os.path.join(root, images_dir)) else None
    rows, missing = [], []
    for r in csv.DictReader(open(entries, newline="")):
        name = r["Image Index"]
        if have is not None and name not in have:
            missing.append(name)
            continue
        rows.append(dict(path=f"{images_dir}/{name}", findings=r["Finding Labels"], patient=f"pt{int(r['Patient ID']):05d}",
                         sex=r["Patient Gender"].strip().upper(), age_band=age_band(r["Patient Age"]),
                         view=r["View Position"].strip().upper(), followup=r["Follow-up #"],
                         split="test" if name in test else "train"))
    if missing:
        print(f"  {len(missing)} listed images not found under {images_dir}/ (e.g. {missing[:3]}); dropped")
    by_pt = defaultdict(set)
    for r in rows:
        by_pt[r["patient"]].add(r["split"])
    mixed = [p for p, s in by_pt.items() if len(s) > 1]
    assert not mixed, f"official lists put {len(mixed)} patients on both sides, e.g. {mixed[:3]}"
    if patients:  # closed-set re-identification: the `patients` patients with the most images (>= min_images)
        n_img = Counter(r["patient"] for r in rows)
        keep = {p for p, n in sorted(n_img.items(), key=lambda kv: (-kv[1], kv[0]))[:patients] if n >= min_images}
        rows = [dict(r, image=r["path"]) for r in rows if r["patient"] in keep]
        print(f"  patient subset: {len(keep)} patients with >= {min_images} images")
    summary("cxr14", rows, [], ["patient", "sex", "age_band", "view", "split"])
    cols = ["path", "findings", "patient", "sex", "age_band", "view", "followup", "split"] + (["image"] if patients else [])
    write(rows, out, cols)
    return rows


# ---------------------------------------------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="dataset", required=True)
    a = sub.add_parser("ntu")
    a.add_argument("root"), a.add_argument("out")
    a.add_argument("--kind", choices=["rgb", "depth", "ir"], default="rgb")
    a.add_argument("--max-action", type=int, default=None, help="60 keeps the NTU RGB+D 60 classes")
    a.add_argument("--setups", default=None, help="e.g. 1-17 (NTU 60) or 1-32 (NTU 120)")
    a.add_argument("--cameras", default=None, help="e.g. 2 or 1,2,3")
    a = sub.add_parser("toyota")
    a.add_argument("root"), a.add_argument("out")
    a = sub.add_parser("etri")
    a.add_argument("root"), a.add_argument("out")
    a.add_argument("--cameras", default=None, help="e.g. 2,6 (two platforms at 120 cm) to bound storage")
    a = sub.add_parser("cxr14")
    a.add_argument("root"), a.add_argument("out")
    a.add_argument("--entries", required=True)
    a.add_argument("--test-list", required=True)
    a.add_argument("--images-dir", default="images")
    a.add_argument("--patients", type=int, default=0, help="> 0 builds the closed-set patient re-identification subset")
    a.add_argument("--min-images", type=int, default=20)
    args = ap.parse_args(argv)
    if args.dataset == "ntu":
        ntu(args.root, args.out, args.kind, args.max_action, args.setups, args.cameras)
    elif args.dataset == "toyota":
        toyota(args.root, args.out)
    elif args.dataset == "etri":
        etri(args.root, args.out, args.cameras)
    else:
        cxr14(args.root, args.out, args.entries, args.test_list, args.images_dir, args.patients, args.min_images)


if __name__ == "__main__":
    main()
