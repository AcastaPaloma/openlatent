"""Check every public-suite description against the real harness code, without any data.

For each dataset this script writes empty files (or empty frame folders) named exactly like the real release into a
temporary directory, builds the item table with make_tables.py where the description needs one, and then runs the
harness's own code on it:

    privharness.ingest.read_rows / build_targets   rows, targets, classes, labels
    privharness.ingest.make_split                  the description's split rule
    privharness.spec.Spec.validate                 recordings never on both sides, labels in range, groups present
    privharness.protocols.build                    every protocol the planner would schedule, feasible or skipped

Decoding is the only stage not exercised: items are given a nominal 64 frames each (the step that builds them
mirrors ingest.ingest's loop). Run from research/privacy-obfuscation:

    uv run --project ../.. python suites/public/validate_suite.py [--keep DIR]

Exit status 1 if any description fails.
"""

import argparse
import copy
import json
import os
import shutil
import sys
import tempfile
import traceback
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # research/privacy-obfuscation, for privharness
sys.path.insert(0, HERE)

import make_tables  # noqa: E402
from privharness import ingest, protocols  # noqa: E402
from privharness import spec as S  # noqa: E402


def touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()


# ---------------------------------------------------------------------------------------------------------------
# synthetic releases: names follow each dataset's convention; counts are small but keep every structural feature
# (several cameras per performance, several setups, both age groups, multi-image patients)


def fake_ntu(root, kind="rgb"):
    """3 setups x 3 cameras x 12 performers x 2 replications x 6 actions, NTU-60 and NTU-120 action ids."""
    for s in (1, 2, 18):
        for c in (1, 2, 3):
            for p in range(1, 13):
                for r in (1, 2):
                    for a in (1, 2, 3, 59, 60, 61 if s == 18 else 4):
                        stem = f"S{s:03d}C{c:03d}P{p:03d}R{r:03d}A{a:03d}"
                        if kind == "rgb":
                            touch(os.path.join(root, "nturgb+d_rgb", stem + "_rgb.avi"))
                        else:
                            touch(os.path.join(root, stem, "000001.png"))
    touch(os.path.join(root, "nturgb+d_rgb", "README.txt"))


def fake_uav(root):
    for p in range(0, 12):
        for s in (0, 1):
            g = 1 if p % 3 else 2
            for a in (0, 1, 31, 154):
                for r in (0, 1):
                    name = (f"P{p:03d}S{s:02d}G{g}0B{p % 2}0H{(p + s) % 2}0UC{(p + s) % 12:02d}{1 + s}000"
                            f"LC{(p * 3) % 12:02d}{1 + (p % 3)}000A{a:03d}R{r}_0913{(p + a) % 24:02d}58.avi")
                    touch(os.path.join(root, "RGB", name))


def fake_toyota(root):
    actions = ["Cook.Cleandishes", "Drink.Fromcup", "Walk", "Sitdown", "Readbook"]
    subjects = [3, 4, 6, 7, 9, 12, 13, 15, 17, 19, 25, 2, 10, 11, 14, 16, 18, 20]
    for p in subjects:
        for v in (1, 2, 3):
            for c in (1, 2, 3, 7):
                for i, a in enumerate(actions):
                    touch(os.path.join(root, "mp4", f"{a}_p{p:02d}_r{i:02d}_v{v:02d}_c{c:02d}.mp4"))


def fake_etri(root):
    for p in list(range(1, 13)) + list(range(51, 63)):
        for a in (1, 2, 55):
            for g in (1, 2):
                for c in range(1, 9):
                    sub = "RGB_P001-P050" if p <= 50 else "RGB_P051-P100"
                    touch(os.path.join(root, sub, f"A{a:03d}_P{p:03d}_G{g:03d}_C{c:03d}.mp4"))


def fake_cxr14(root):
    """40 patients, 1-30 images each, official-style lists, a few odd ages; returns (entries, test_list)."""
    import random
    rng = random.Random(0)
    findings = ["No Finding", "Effusion", "Atelectasis|Effusion", "Infiltration", "Mass|Nodule", "Hernia"]
    lines, test = ["Image Index,Finding Labels,Follow-up #,Patient ID,Patient Age,Patient Gender,View Position,"
                   "OriginalImage[Width,Height],OriginalImagePixelSpacing[x,y]"], []
    for pid in range(1, 41):
        n = 30 if pid <= 12 else rng.randint(1, 6)
        sex, age = rng.choice("MF"), rng.randint(18, 90) if pid != 7 else 412
        for k in range(n):
            name = f"{pid:08d}_{k:03d}.png"
            touch(os.path.join(root, "images", name))
            lines.append(f"{name},{rng.choice(findings)},{k},{pid},{age},{sex},{rng.choice(['PA', 'AP'])},1024,1024,0.143,0.143")
            if pid % 4 == 0:
                test.append(name)
    entries, tl = os.path.join(root, "Data_Entry_2017_v2020.csv"), os.path.join(root, "test_list.txt")
    open(entries, "w").write("\n".join(lines) + "\n")
    open(tl, "w").write("\n".join(test) + "\n")
    return entries, tl


def fake_casia(root):
    for p in range(1, 21):
        for cond, seqs in (("nm", range(1, 7)), ("bg", (1, 2)), ("cl", (1, 2))):
            for q in seqs:
                for v in range(0, 181, 18):
                    touch(os.path.join(root, f"{p:03d}", f"{p:03d}-{cond}-{q:02d}-{v:03d}.avi"))


# ---------------------------------------------------------------------------------------------------------------


def build_spec(desc, base):
    """read_rows -> build_targets -> items (as ingest.ingest builds them, 64 nominal frames) -> make_split -> Spec."""
    rows = ingest.read_rows(desc, base)
    assert rows, "no rows matched"
    targets, labels = ingest.build_targets(desc, rows)
    kinds = Counter(ingest.media_kind(r["_path"]) for r in rows)
    assert None not in kinds, f"unsupported media kinds in {sorted({r['_path'] for r in rows})[:3]}"
    modality = desc.get("modality") or ("image" if set(kinds) == {"image"} else "video")
    group_cols = {"source": None, **desc.get("groups", {})}
    items, dropped = [], Counter()
    for i, r in enumerate(rows):
        p = r["_path"]
        if not labels.get(i):
            dropped["no labels"] += 1
            continue
        groups = {g: (os.path.relpath(p, base) if col is None else str(r.get(col, ""))) for g, col in group_cols.items()}
        items.append(dict(id=f"{abs(hash(p)):016x}_1_64", frames=f"frames/{abs(hash(p)):016x}.npy", start=1, end=64,
                          labels=labels[i], groups=groups, _row=r))
    split = ingest.make_split(desc, items, targets)
    for it in items:
        it["split"] = split[it["id"]]
    spec = S.Spec(name=desc["name"], modality=modality, size=[112, 112], channels=3, targets=targets,
                  groups=list(group_cols), items=[{k: v for k, v in it.items() if k != "_row"} for it in items],
                  meta=desc.get("meta", {}))
    return spec, rows, kinds, dropped


def check(name, desc_file, data_root, table=None):
    """Point the description at the synthetic data, run the harness code, return a result dict."""
    desc = json.load(open(os.path.join(HERE, desc_file)))
    d = copy.deepcopy(desc)
    if "folder" in d:
        d["folder"]["root"] = data_root
    else:
        d["table"], d["media_root"] = table, data_root
    spec, rows, kinds, dropped = build_spec(d, HERE)
    warnings = spec.validate()
    res = dict(name=name, description=desc_file, rows=len(rows), media=dict(kinds), items=len(spec.items),
               dropped=dict(dropped), train=len(spec.split("train")), test=len(spec.split("test")),
               targets={t.name: f"{t.role} {t.kind} {t.n} classes" for t in spec.targets},
               groups=spec.groups, warnings=warnings, protocols={})
    for s in spec.secrets:
        tr = {it["labels"][s.name] for it in spec.split("train") if s.name in it["labels"]}
        te = {it["labels"][s.name] for it in spec.split("test") if s.name in it["labels"]}
        if s.kind == "multiclass":
            res[f"{s.name}_classes_train/test/total"] = f"{len(tr)}/{len(te)}/{s.n}"
        names = [p for p in protocols.candidates(spec) if s.kind == "multiclass" or p == "within"]
        for pname in names:
            pr = protocols.build(spec, s, pname)
            res["protocols"][f"{s.name}:{pname}"] = (f"skip ({pr['skip']})" if "skip" in pr else
                                                     f"{len(pr['train'])} train / {len(pr['test'])} test")
            if "skip" not in pr and len(pr["test"]) == 0:
                res["protocols"][f"{s.name}:{pname}"] += "  <- EMPTY test set after removing shared recordings"
    return res


# names quoted by the dataset owners or public loaders, with the columns they must yield
DOCUMENTED = [
    ("uav_human.json", "P070S01G10B00H10UC102000LC092000A031R0_09131758.avi",  # sutdcv/UAV-Human README
     dict(subject="070", setup="01", gender="1", backpack="0", hat="1", upper_colour="10", upper_style="2", action="031")),
    ("ntu60_rgb_crossview.json", "nturgb+d_rgb/S001C002P003R002A013_rgb.avi",  # shahroudy/NTURGB-D README
     dict(setup="001", camera="002", performer="003", replication="002", action="013")),
    ("casia_b.json", "001/001-nm-01-090.avi", dict(subject="001", condition="nm", seq="01", view="090", walk="001-nm-01")),
]


def check_documented():
    import re
    out = []
    for desc_file, name, want in DOCUMENTED:
        pat = json.load(open(os.path.join(HERE, desc_file)))["folder"]["pattern"]
        m = re.fullmatch(pat, name)
        got = m.groupdict() if m else None
        ok = bool(m) and all(got.get(k) == v for k, v in want.items())
        out.append((ok, desc_file, name, got))
    for line, want in (("Cook.Cleandishes_p02_r00_v02_c03.mp4", ("Cook.Cleandishes", "02", "02", "03")),):
        m = make_tables.TOYOTA.fullmatch(line)
        out.append((bool(m) and (m["action"], m["p"], m["v"], m["c"]) == want, "make_tables.TOYOTA", line, m and m.groupdict()))
    m = make_tables.ETRI.fullmatch("A001_P001_G001_C001.mp4")
    out.append((bool(m), "make_tables.ETRI", "A001_P001_G001_C001.mp4", m and m.groups()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", default=None, help="write the synthetic tree here and keep it")
    a = ap.parse_args()
    tmp = a.keep or tempfile.mkdtemp(prefix="privharness_public_suite_")
    os.makedirs(tmp, exist_ok=True)
    tables = os.path.join(tmp, "tables")
    D = lambda *p: os.path.join(tmp, *p)  # noqa: E731
    cases = []

    fake_ntu(D("ntu_rgb"))
    make_tables.ntu(D("ntu_rgb"), os.path.join(tables, "ntu60_rgb.csv"), "rgb", max_action=60, setups="1-17")
    make_tables.ntu(D("ntu_rgb"), os.path.join(tables, "ntu120_rgb.csv"), "rgb", cameras="2")
    cases += [("NTU RGB+D 60", "ntu60_rgb.json", D("ntu_rgb"), os.path.join(tables, "ntu60_rgb.csv")),
              ("NTU RGB+D 120 (camera 2)", "ntu120_rgb.json", D("ntu_rgb"), os.path.join(tables, "ntu120_rgb.csv")),
              ("NTU RGB+D 60 cross-view", "ntu60_rgb_crossview.json", D("ntu_rgb"), None)]
    fake_ntu(D("ntu_depth8"), kind="depth")
    make_tables.ntu(D("ntu_depth8"), os.path.join(tables, "ntu60_depth.csv"), "depth", max_action=60, setups="1-17")
    cases.append(("NTU RGB+D 60 depth", "ntu60_depth.json", D("ntu_depth8"), os.path.join(tables, "ntu60_depth.csv")))

    fake_uav(D("uav_human"))
    cases.append(("UAV-Human", "uav_human.json", D("uav_human"), None))

    fake_toyota(D("toyota_smarthome"))
    make_tables.toyota(D("toyota_smarthome"), os.path.join(tables, "toyota_smarthome.csv"))
    cases.append(("Toyota Smarthome", "toyota_smarthome.json", D("toyota_smarthome"), os.path.join(tables, "toyota_smarthome.csv")))

    fake_etri(D("etri_activity3d"))
    make_tables.etri(D("etri_activity3d"), os.path.join(tables, "etri.csv"), cameras="2,6")
    cases += [("ETRI-Activity3D identity", "etri_identity.json", D("etri_activity3d"), os.path.join(tables, "etri.csv")),
              ("ETRI-Activity3D age group", "etri_age.json", D("etri_activity3d"), os.path.join(tables, "etri.csv"))]

    entries, tl = fake_cxr14(D("cxr14"))
    make_tables.cxr14(D("cxr14"), os.path.join(tables, "cxr14.csv"), entries, tl)
    make_tables.cxr14(D("cxr14"), os.path.join(tables, "cxr14_patients.csv"), entries, tl, patients=200, min_images=20)
    cases += [("ChestX-ray14 demographics", "cxr14_demographics.json", D("cxr14"), os.path.join(tables, "cxr14.csv")),
              ("ChestX-ray14 patients", "cxr14_patients.json", D("cxr14"), os.path.join(tables, "cxr14_patients.csv"))]

    fake_casia(D("casia_b"))
    cases.append(("CASIA-B", "casia_b.json", D("casia_b"), None))

    ok = True
    print("\ndocumented example names:")
    for good, where, name, got in check_documented():
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {where}: {name} -> {got}")
    print()
    for name, desc_file, root, table in cases:
        try:
            r = check(name, desc_file, root, table)
            print(f"PASS  {name} ({desc_file})")
            print("      " + json.dumps({k: v for k, v in r.items() if k not in ("name", "description")}, indent=1).replace("\n", "\n      "))
        except Exception as e:  # report and continue so one failure does not hide the others
            ok = False
            print(f"FAIL  {name} ({desc_file}): {type(e).__name__}: {e}")
            traceback.print_exc(limit=3)
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nall descriptions pass" if ok else "\nsome descriptions FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
