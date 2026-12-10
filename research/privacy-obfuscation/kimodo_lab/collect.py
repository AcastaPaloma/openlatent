"""Pull Kimodo Identity Lab results from the VM (JSON/markdown only, never frames) and write the summary tables.

    python3 kimodo_lab/collect.py [--host user@gpu-host]  (or KLAB_HOST) [--no-pull]

Writes results/kimodo_lab/<variant>/{screen,profile,plan,report}.json|md, results/kimodo_lab/SUMMARY.md and
kimodo_lab/demo/data/screens.json.
"""

import argparse
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PO = os.path.dirname(HERE)
OUT = os.path.join(PO, "results", "kimodo_lab")
VARIANTS = ["full", "body", "style", "habit", "look", "none", "rs_root", "rs_hands", "subtle_full", "subtle_style", "subtle_habit",
            "subtlereal_full", "subtlezoom_full", "subtlenarrow_full", "subtletilt_full",
            "v2_full", "v2_body", "v2_style", "v2_habit", "v2_look", "v2_none", "open_full"]
VLAB = {"full": "all cues", "body": "body only", "style": "style only", "habit": "habit only", "look": "look only",
        "none": "no cue (control)", "rs_root": "Kimodo re-synth: path", "rs_hands": "Kimodo re-synth: path+hands",
        "subtle_full": "subtle: all cues", "subtle_style": "subtle: style only", "subtle_habit": "subtle: habit only",
        "subtlereal_full": "subtle + camera realism", "subtlezoom_full": "subtle + realism + zoom +-25%",
        "subtlenarrow_full": "... + stature spread x0.6",
        "subtletilt_full": "... + camera height/tilt",
        **{f"v2_{k}": f"v2 (24 people, calibrated): {v}" for k, v in (("full", "all cues"), ("body", "body only"),
           ("style", "style only"), ("habit", "habit only"), ("look", "look only"), ("none", "control"))},
        "open_full": "open set: 40 prompts, 24 people (video)"}


def pull(host):
    os.makedirs(OUT, exist_ok=True)
    inc = ["--include=*/", "--include=*.json", "--include=*.md", "--include=*.log", "--include=*.svg", "--exclude=frames/***",
           "--exclude=extras/***", "--exclude=*"]
    for v in VARIANTS:
        subprocess.run(["rsync", "-az", "--prune-empty-dirs", *inc, f"{host}:klab/datasets/kimodo_{v}/", os.path.join(OUT, v) + "/"],
                       check=False, stderr=subprocess.DEVNULL)
    # real KTH re-screened on the VM with the re-anchored canonical candidates
    subprocess.run(["rsync", "-az", f"{host}:klab/open_traces/trace_results.json", OUT + "/open_trace_results.json"],
                   check=False, stderr=subprocess.DEVNULL)
    subprocess.run(["rsync", "-az", "--prune-empty-dirs", "--no-links", *inc, f"{host}:klab/datasets/kth_ilic/",
                    os.path.join(OUT, "kth_ilic") + "/"], check=False, stderr=subprocess.DEVNULL)
    subprocess.run(["rsync", "-az", "--include=*.json", "--include=*.log", "--exclude=models/***", "--exclude=*/",
                    f"{host}:klab/results/", OUT + "/vm/"], check=False, stderr=subprocess.DEVNULL)
    subprocess.run(["rsync", "-az", f"{host}:klab/results/attack/attack_results.json", OUT + "/"], check=False,
                   stderr=subprocess.DEVNULL)
    for extra in ("rs", "subtle", "v2", "open", "fixnames"):
        subprocess.run(["rsync", "-az", f"{host}:klab/results/attack_{extra}/attack_results.json",
                        OUT + f"/attack_results_{extra}.json"], check=False, stderr=subprocess.DEVNULL)


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def fmt(x, nd=1):
    return "–" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("KLAB_HOST"))
    ap.add_argument("--no-pull", action="store_true")
    a = ap.parse_args()
    if not a.no_pull:
        if not a.host:
            ap.error("--host (or KLAB_HOST) is required unless --no-pull")
        pull(a.host)
    screens = {v: load(os.path.join(OUT, v, "screen.json")) for v in VARIANTS}
    # archived KTH screen (results/harness), overlaid with the VM re-screen as its candidates finish (same split/harness)
    kth = {**(load(os.path.join(PO, "results", "harness", "kth_ilic", "screen.json")) or {}),
           **(load(os.path.join(OUT, "kth_ilic", "screen.json")) or {})} or None
    att = {}
    # fixnames last: stick cells re-attacked with corrected joint names replace the shifted-limb ones
    for fn in ("attack_results.json", "attack_results_rs.json", "attack_results_subtle.json", "attack_results_v2.json",
               "attack_results_open.json", "attack_results_fixnames.json"):
        att.update(load(os.path.join(OUT, fn)) or {})
    lines = ["# Kimodo Identity Lab — results", "",
             "Synthetic KTH: 16 personas x 6 KTH actions x 4 takes (3 train / 1 test), 120x160 RGB, 25 fps, 4 s clips.",
             "Variants differ in which identity channel varies between people (see kimodo_lab/GOAL.md).", ""]

    # A. identifiability of each channel on raw footage (harness screen: retrained attacker on raw)
    lines += ["## A. How identifiable is each channel on raw footage (harness screen, identity top-1 %)", "",
              "| variant | identity % [95% CI] | chance % | action % |", "|---|---:|---:|---:|"]
    for v in VARIANTS:
        s = screens[v]
        if not s or "raw" not in s:
            lines.append(f"| {VLAB[v]} | not run yet | | |")
            continue
        pi, pa = s["raw"]["probes"]["identity"], s["raw"]["probes"]["action"]
        lines.append(f"| {VLAB[v]} | {fmt(pi['score'])} [{fmt(pi['lo'])}, {fmt(pi['hi'])}] | {fmt(pi['chance'])} | {fmt(pa['score'])} |")
    if kth:
        pi = kth["raw"]["probes"]["identity"]
        lines.append(f"| *real KTH (ilic)* | {fmt(pi['score'])} [{fmt(pi['lo'])}, {fmt(pi['hi'])}] | {fmt(pi['chance'])} | {fmt(kth['raw']['probes']['action']['score'])} |")
    lines.append("")

    # B. screen privacy per candidate per variant
    cands = []
    for s in [screens["full"], kth]:
        for c in (s or {}):
            if c not in cands:
                cands.append(c)
    lines += ["## B. Screen privacy by disguise and identity channel (privacy 0-100, higher = more hidden)", "",
              "privacy = 100 x (1 - leakage) relative to raw footage of the same variant; '·' = channel not identifiable on "
              "raw footage there, so leakage is undefined. Utility = action retained (full variant).", "",
              "| disguise | " + " | ".join(VLAB[v] for v in VARIANTS) + " | utility (full) | *KTH privacy* | *KTH utility* |",
              "|---|" + "---:|" * (len(VARIANTS) + 3)]
    for c in cands:
        row = []
        for v in VARIANTS:
            s = (screens[v] or {}).get(c)
            row.append("·" if not s or s.get("privacy") is None else fmt(100 * s["privacy"], 0))
        f = (screens["full"] or {}).get(c) or {}
        k = (kth or {}).get(c) or {}
        lines.append(f"| {c} | " + " | ".join(row) + f" | {fmt(100 * f['utility'], 0) if f.get('utility') is not None else '–'}"
                     f" | {fmt(100 * k['privacy'], 0) if k.get('privacy') is not None else '–'}"
                     f" | {fmt(100 * k['utility'], 0) if k.get('utility') is not None else '–'} |")
    lines.append("")

    # C. demo attackers (Tiny3D) incl. ground-truth disguises
    if att:
        views = []
        for k in att:
            vw = k.split("/")[1]
            if vw not in views:
                views.append(vw)
        lines += ["## C. Tiny3D attacker, identity top-1 % (one family, one seed: optimistic privacy)", "",
                  "| disguise | " + " | ".join(VLAB[v] for v in VARIANTS) + " | action % (full) |", "|---|" + "---:|" * (len(VARIANTS) + 1)]
        for vw in views:
            def g(v, t):
                ks = [k for k in att if k.startswith(f"{v}/{vw}/{t}/")]
                return None if not ks else 100 * sum(att[k]["acc"] for k in ks) / len(ks)
            lines.append(f"| {vw} | " + " | ".join(fmt(g(v, 'identity'), 0) for v in VARIANTS) + f" | {fmt(g('full', 'action'), 0)} |")
        lines += ["", "Chance: identity 6.25 %, action 16.7 %.", ""]

    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    demo = os.path.join(HERE, "demo", "data")
    if os.path.isdir(demo):
        json.dump({**{v: s for v, s in screens.items() if s}, **({"kth": kth} if kth else {})},
                  open(os.path.join(demo, "screens.json"), "w"))
        if att:
            json.dump(att, open(os.path.join(demo, "attack_results.json"), "w"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
