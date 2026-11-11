"""The own-videos suite (suites/own_videos): its descriptions read the naming convention through the real ingest, and
its preflight refuses footage with nothing to hide. Run from research/privacy-obfuscation:
python -m pytest tests/test_own_videos.py"""

import importlib.util
import json
import os

import pytest

SUITE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "suites", "own_videos")
NAMES = ["p01_jump_home_t1.mp4", "p01_punch_home_t1_c01.mp4", "p01_punch_home_t1_c02.mp4", "p02_jump_park_t2.mov",
         "alice/p03_wave_home_t1.mp4", "p02_jump_park.mp4", "notes.txt", "p01_jump_home_t1_extra.mp4"]


def load(name):
    return json.load(open(os.path.join(SUITE, name)))


def check_videos():
    spec = importlib.util.spec_from_file_location("check_videos", os.path.join(SUITE, "check_videos.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def touch(folder, names):
    for n in names:
        p = folder / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")


@pytest.mark.parametrize("desc_file,secret", [("description.json", "identity"), ("description_solo.json", "outfit")])
def test_naming_convention_reads_through_the_real_ingest(tmp_path, desc_file, secret):
    ingest = pytest.importorskip("privharness.ingest")
    touch(tmp_path, NAMES)
    desc = {**load(desc_file), "folder": {**load(desc_file)["folder"], "root": str(tmp_path)}}
    rows = ingest.read_rows(desc, str(tmp_path))
    targets, labels = ingest.build_targets(desc, rows)
    # the 4-slot names match, with or without a clip suffix and inside sub-folders; 3- and 5-slot names do not
    assert sorted(os.path.basename(r["_path"]) for r in rows) == sorted(os.path.basename(n) for n in NAMES[:5])
    assert [t.name for t in targets] == ["action", secret]
    assert [t.classes for t in targets] == [["jump", "punch", "wave"], ["p01", "p02", "p03"]]
    assert len(labels) == 5
    # clips cut from one take share a recording, so the split keeps them together
    rec = {os.path.basename(r["_path"]): r["recording"] for r in rows}
    assert rec["p01_punch_home_t1_c01.mp4"] == rec["p01_punch_home_t1_c02.mp4"] == "p01_punch_home_t1"
    assert desc["groups"]["source"] == "recording" and desc["split"]["by"] == secret


def test_descriptions_name_both_roles_and_a_valid_split():
    from privharness.ui import server
    for f in ("description.json", "description_solo.json"):
        d = load(f)
        server.check_description(d)
        assert d["split"]["mode"] == "stratified" and 0 < d["split"]["test_fraction"] < .5


def test_preflight_refuses_a_single_person(tmp_path):
    cv = check_videos()
    touch(tmp_path, [f"me_{a}_home_t{t}.mp4" for a in ("jump", "punch") for t in (1, 2, 3, 4)])
    findings, counts = cv.check(str(tmp_path), cv.load_description(False), decode=False)
    errors = [m for lvl, m in findings if lvl == "error"]
    assert counts["secrets"] == 1 and any("nothing to hide" in m for m in errors)


def test_preflight_passes_enough_people_and_flags_gaps(tmp_path):
    cv = check_videos()
    names = [f"p{p:02d}_{a}_{s}_t{t}.mp4" for p in range(1, 13) for a in ("jump", "punch", "wave") for s in ("home", "park")
             for t in (1, 2)]
    touch(tmp_path, [n for n in names if n != "p12_wave_park_t2.mp4"] + ["p12-wave.mp4"])
    findings, counts = cv.check(str(tmp_path), cv.load_description(False), decode=False)
    assert not [m for lvl, m in findings if lvl == "error"]
    warns = " ".join(m for lvl, m in findings if lvl == "warn")
    assert counts["secrets"] == 12 and "p12-wave.mp4" in warns and "clips" in warns
