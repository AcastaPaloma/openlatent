"""Run the robust-demo evaluations on one GPU host (system python, cwd = research/privacy-obfuscation).

    python -m rdemo.run prep <root> [--cands raw,blur8,pose,pose_canon,bdq_down32]   profile + plan + candidates
    python -m rdemo.run arm-plan <root> <arm_root>                                   arm uses the raw set's plan
    python -m rdemo.run queue <jobs.txt> --gpus 0,1,2,3 [--per-gpu 1]                run `<root> <candidate>` lines
    python -m rdemo.run status <datasets_dir> [--md out.md]                          one table of every finished eval

Scores in `status` (0-100, higher = better):
    U   utility kept    (u - chance) / (u_raw - chance), best utility model
    A   identity score of the WORST-case attacker (highest over retrained, frozen, skeleton) under `within`
    P   privacy         1 - clip((A - chance) / (A_raw - chance), 0, 1): 100 = attackers at chance
Chance: 100/n for multiclass top-1; mean class prevalence on the test split for multilabel mAP.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def prep(root, cands):
    from privharness import candidates as C
    from privharness import planner, profile
    from privharness import spec as S
    spec = S.load(root)
    if not os.path.exists(os.path.join(root, "profile.json")):
        profile.profile(root, log=print)
    prof = json.load(open(os.path.join(root, "profile.json")))
    plan_path = os.path.join(root, "plan.json")
    if not os.path.exists(plan_path):
        planner.save(root, planner.plan(spec, prof, budget=8))
    plan = json.load(open(plan_path))
    cat = {c["name"]: c for c in C.catalogue(spec.modality)}
    for c in cands:
        plan["candidates"].setdefault(c, cat[c])
    json.dump(plan, open(plan_path, "w"), indent=1)
    print(f"plan: {sorted(plan['candidates'])}; attackers {plan['attackers']}; protocols {plan['protocols']}")


def arm_plan(root, arm_root):
    import shutil
    for fn in ("profile.json", "plan.json"):
        shutil.copy(os.path.join(root, fn), os.path.join(arm_root, fn))


def queue(jobs_file, gpus, per_gpu, log_path):
    """Lines `<root> <candidate> [extra args]`; a finished eval (eval/<candidate>/result.json) is skipped. Re-reads the
    file whenever a slot frees, so jobs can be appended while it runs."""
    slots = [g for g in gpus for _ in range(per_gpu)]
    running = {}  # slot index -> (key, Popen, fh)
    started = set()

    def log(m):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
        print(line, flush=True)
        open(log_path, "a").write(line + "\n")

    while True:
        jobs = [ln.split() for ln in open(jobs_file) if ln.strip() and not ln.startswith("#")]
        todo = [j for j in jobs if f"{j[0]}|{j[1]}" not in started and not os.path.exists(os.path.join(j[0], "eval", j[1], "result.json"))]
        for i, slot in enumerate(slots):
            if i in running or not todo:
                continue
            j = todo.pop(0)
            key = f"{j[0]}|{j[1]}"
            started.add(key)
            os.makedirs(os.path.join(j[0], "logs"), exist_ok=True)
            fh = open(os.path.join(j[0], "logs", f"{j[1]}.log"), "a")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(slot), "PYTHONUNBUFFERED": "1", "TQDM_DISABLE": "1"}
            p = subprocess.Popen([sys.executable, "-m", "privharness.evaluate", *j], cwd=HERE, stdout=fh, stderr=subprocess.STDOUT, env=env)
            running[i] = (key, p, fh)
            log(f"start {key} on gpu {slot} (pid {p.pid})")
        for i, (key, p, fh) in list(running.items()):
            if p.poll() is not None:
                fh.close()
                del running[i]
                log(f"{'done' if p.returncode == 0 else f'FAILED exit {p.returncode}'} {key}")
        if not running and not todo:
            log("queue empty")
            return
        time.sleep(20)


def _chance(spec, target):
    t = next(x for x in spec["targets"] if x["name"] == target)
    test = [it["labels"][target] for it in spec["items"] if it["split"] == "test" and target in it["labels"]]
    if t["kind"] == "multiclass":
        return 100.0 / len(t["classes"])
    return 100.0 * float(np.mean(np.array(test, float).mean(0)))


def _worst(res, secret="identity", protocol="within"):
    r = res.get("secrets", {}).get(secret, {}).get(protocol, {})
    best, who = None, None
    for kind in ("retrained", "frozen"):
        for arch, v in r.get(kind, {}).items():
            if not (isinstance(v, dict) and "score" in v):
                continue
            if best is None or v["score"] > best:
                best, who = v["score"], f"{kind}/{arch}"
    return best, who


def _util(res):
    u = {k: v for k, v in res.get("utility", {}).get("action", {}).items() if isinstance(v, dict) and "score" in v}
    if not u:
        return None, None
    arch = max(u, key=lambda k: u[k]["score"])
    return u[arch]["score"], arch


def status(ddir, md=None):
    rows = []
    for root in sorted(glob.glob(os.path.join(ddir, "*"))):
        if not os.path.exists(os.path.join(root, "dataset.json")):
            continue
        base = os.path.basename(root).split("__")[0]
        arm = os.path.basename(root).split("__")[1] if "__" in root else None
        spec = json.load(open(os.path.join(root, "dataset.json")))
        for f in sorted(glob.glob(os.path.join(root, "eval", "*", "result.json"))):
            res = json.load(open(f))
            cand = os.path.basename(os.path.dirname(f))
            name = arm if arm and cand == "raw" else cand
            u, uarch = _util(res)
            a, who = _worst(res)
            rows.append(dict(set=base, arm=name, u=u, uarch=uarch, a=a, who=who, minutes=res.get("minutes"),
                             cu=_chance(spec, "action"), ca=_chance(spec, "identity")))
    raw = {r["set"]: r for r in rows if r["arm"] == "raw"}
    lines = ["| set | arm | action | U | identity (worst attacker) | P | min |", "|---|---|---:|---:|---|---:|---:|"]
    for r in rows:
        rr = raw.get(r["set"])
        U = P = None
        if rr and r["u"] is not None and rr["u"] - r["cu"] > 2:
            U = 100 * (r["u"] - r["cu"]) / (rr["u"] - r["cu"])
        if rr and r["a"] is not None and rr["a"] - r["ca"] > 2:
            P = 100 * (1 - float(np.clip((r["a"] - r["ca"]) / (rr["a"] - r["ca"]), 0, 1)))
        f = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
        lines.append(f"| {r['set']} | {r['arm']} | {f(r['u'])} | {f(U)} | {f(r['a'])} ({r['who']}; chance {r['ca']:.1f}) | {f(P)} | "
                     f"{f(r['minutes'])} |")
    out = "\n".join(lines)
    print(out)
    if md:
        open(md, "w").write(out + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep")
    a.add_argument("root")
    a.add_argument("--cands", default="raw,blur8,pose,pose_canon,bdq_down32")
    a = sub.add_parser("arm-plan")
    a.add_argument("root")
    a.add_argument("arm_root")
    a = sub.add_parser("queue")
    a.add_argument("jobs")
    a.add_argument("--gpus", default="0")
    a.add_argument("--per-gpu", type=int, default=1)
    a.add_argument("--log", default=os.path.expanduser("~/klab/results/queue.log"))
    a = sub.add_parser("status")
    a.add_argument("ddir")
    a.add_argument("--md", default=None)
    x = ap.parse_args()
    if x.cmd == "prep":
        prep(x.root, x.cands.split(","))
    elif x.cmd == "arm-plan":
        arm_plan(x.root, x.arm_root)
    elif x.cmd == "queue":
        queue(x.jobs, x.gpus.split(","), x.per_gpu, x.log)
    else:
        status(x.ddir, x.md)


if __name__ == "__main__":
    main()
