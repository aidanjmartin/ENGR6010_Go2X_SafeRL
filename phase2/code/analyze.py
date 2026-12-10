"""Tables and figures of the Phase 2 simulation study from building_sim/results/phase2/runs/results/*.json.

    ~/Go2X_Tello_Team/.venv/bin/python phase2/analyze.py

Writes building_sim/results/phase2/tables/*.md and summary.json, and figures/success_by_level.png.
Success rates carry Wilson 95% intervals. Paired differences use only scenes that every compared method finished
(errors excluded and counted); their 95% intervals come from 2,000 bootstrap resamples of rooms (all seeds of a
room together). Time to success is simulated time from the start to the final stop, successes only.
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path.home() / "Go2X_Tello_Team/building_sim/results/phase2"
METHODS = ["deterministic", "probabilistic", "learned"]
SHORT = {"deterministic": "D", "probabilistic": "P", "learned": "L"}
LEVELS = ["L0", "L1", "L2", "L3"]
PAIRS = [("learned", "deterministic"), ("learned", "probabilistic"), ("probabilistic", "deterministic")]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def load(runs, all_rooms=False):
    """Results of the scenes that every method finished, without the rooms whose start strip is not clear
    (start_check.json)."""
    skip = set() if all_rooms else set(json.loads((ROOT / "start_check.json").read_text())["excluded"])
    R = {}
    for f in sorted((runs / "results").glob("*.json")):
        r = json.loads(f.read_text())
        if f"f{r['floor']}_{r['room']}" in skip:
            continue
        R[(r["scene"], r["method"])] = r
    methods = {m for _, m in R}                            # only scenes that every method in the folder finished
    full = {sc for sc, _ in R if all((sc, m) in R for m in methods)}
    R = {k: r for k, r in R.items() if k[0] in full}
    # only (seed, level) sets that cover every room, so that a seed cut short by the 16:58 stop does not weigh the
    # first rooms of the job order more than the rest
    rooms = {(r["floor"], r["room"]) for r in R.values()}
    per = defaultdict(set)
    for r in R.values():
        per[(r["seed"], r["level"])].add((r["floor"], r["room"]))
    keep = {k for k, v in per.items() if v == rooms}
    return {k: r for k, r in R.items() if (r["seed"], r["level"]) in keep}


def ok(r, strict=False):
    """Success (the brief's rule: front within 0.65 m of the target at the end); strict: and the method itself
    ended with "stopped at the chair"."""
    return r["outcome"] == "success" and (not strict or r["end_reason"].startswith("stopped at the chair"))


def paired(R, lv, a, b, rng, B=2000, strict=False):
    scenes = sorted({s for (s, m) in R if s.split("_")[-1] == lv})
    rows = [(R[(s, a)], R[(s, b)]) for s in scenes if (s, a) in R and (s, b) in R
            and R[(s, a)]["outcome"] != "error" and R[(s, b)]["outcome"] != "error"]
    if not rows:
        return None
    rooms = defaultdict(list)
    for x, y in rows:
        rooms[(x["floor"], x["room"])].append(ok(x, strict) - ok(y, strict))
    keys = list(rooms)
    tot = np.array([sum(rooms[k]) for k in keys], float)
    cnt = np.array([len(rooms[k]) for k in keys], float)
    d = tot.sum() / cnt.sum()
    bs = []
    for _ in range(B):
        i = rng.integers(len(keys), size=len(keys))
        bs.append(tot[i].sum() / cnt[i].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    gain = sum(1 for x, y in rows if ok(x, strict) and not ok(y, strict))
    loss = sum(1 for x, y in rows if not ok(x, strict) and ok(y, strict))
    return {"n": len(rows), "diff": d, "lo": float(lo), "hi": float(hi), "a_only": gain, "b_only": loss}


def main(runs_name="runs", tag=""):
    runs = ROOT / runs_name
    R = load(runs, all_rooms=tag == "_allrooms")
    rng = np.random.default_rng(0)
    (ROOT / "tables").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    S = {"n_results": len(R), "levels": {}}
    S["seeds"] = sorted({r["seed"] for r in R.values()})
    S["scenes"] = {lv: len({r["scene"] for r in R.values() if r["level"] == lv}) for lv in LEVELS}
    S["rooms"] = len({(r["floor"], r["room"]) for r in R.values()})
    t1 = ["| level | method | n | success [95% CI] | wrong target | search failure | error | claimed and right | "
          "median time to success, s | median decisions (successes) |",
          "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for lv in LEVELS:
        S["levels"][lv] = {}
        for m in METHODS:
            rs = [r for (s, mm), r in R.items() if mm == m and r["level"] == lv]
            n = len(rs)
            if not n:
                continue
            k = sum(r["outcome"] == "success" for r in rs)
            wt = sum(r["outcome"] == "wrong_target" for r in rs)
            sf = sum(r["outcome"] == "search_failure" for r in rs)
            er = sum(r["outcome"] == "error" for r in rs)
            claimed = sum(r["outcome"] == "success" and r["end_reason"].startswith("stopped at the chair") for r in rs)
            ts = [r["t_end_s"] for r in rs if r["outcome"] == "success"]
            ds = [r["decisions"] for r in rs if r["outcome"] == "success" and r["decisions"] is not None]
            p, lo, hi = wilson(k, n)
            ends = defaultdict(int)
            for r in rs:
                if r["outcome"] != "success":
                    ends[r["outcome"] + ": " + r["end_reason"].split(" (")[0].split(":")[0]] += 1
            near = defaultdict(int)
            for r in rs:
                if r["outcome"] == "wrong_target":
                    near[",".join(r.get("within_065", [])) or "nothing within 0.65 m"] += 1
            S["levels"][lv][m] = {"n": n, "success": k, "p": p, "lo": lo, "hi": hi, "wrong_target": wt,
                                  "search_failure": sf, "error": er, "claimed_success": claimed,
                                  "median_t_success": float(np.median(ts)) if ts else None,
                                  "median_decisions_success": float(np.median(ds)) if ds else None,
                                  "failure_ends": dict(ends), "wrong_target_near": dict(near)}
            t1.append(f"| {lv} | {m} | {n} | {p:.2f} [{lo:.2f}, {hi:.2f}] | {wt / n:.2f} | {sf / n:.2f} | {er} | "
                      f"{claimed} of {k} | {np.median(ts) if ts else float('nan'):.1f} | "
                      f"{np.median(ds) if ds else float('nan'):.0f} |")
    (ROOT / f"tables/success{tag}.md").write_text("\n".join(t1) + "\n")
    t2 = ["| level | comparison | paired scenes | difference in success [95% CI] | only the first succeeds | only the second succeeds |",
          "| :--- | :--- | ---: | :--- | ---: | ---: |"]
    S["paired"] = {}
    for lv in LEVELS:
        for a, b in PAIRS:
            p = paired(R, lv, a, b, rng)
            if p is None:
                continue
            S["paired"][f"{lv} {a}-{b}"] = p
            t2.append(f"| {lv} | {a} minus {b} | {p['n']} | {p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] | "
                      f"{p['a_only']} | {p['b_only']} |")
    (ROOT / f"tables/paired{tag}.md").write_text("\n".join(t2) + "\n")
    t5 = ["| level | method | strict success [95% CI] | comparison | paired difference [95% CI] |",
          "| :--- | :--- | :--- | :--- | :--- |"]
    S["strict"] = {}
    for lv in LEVELS:
        for m in METHODS:
            rs = [r for (sc_, mm), r in R.items() if mm == m and r["level"] == lv]
            if not rs:
                continue
            k = sum(ok(r, True) for r in rs)
            p_, lo, hi = wilson(k, len(rs))
            S["strict"][f"{lv} {m}"] = {"k": k, "n": len(rs), "p": p_, "lo": lo, "hi": hi}
            t5.append(f"| {lv} | {m} | {p_:.2f} [{lo:.2f}, {hi:.2f}] | | |")
        for a_, b_ in PAIRS:
            pp = paired(R, lv, a_, b_, rng, strict=True)
            if pp is not None:
                S["strict"][f"{lv} {a_}-{b_}"] = pp
                t5.append(f"| {lv} | | | {a_} minus {b_} | {pp['diff']:+.3f} [{pp['lo']:+.3f}, {pp['hi']:+.3f}] |")
    (ROOT / f"tables/strict{tag}.md").write_text("\n".join(t5) + "\n")
    t3 = ["| level | method | ends of failed episodes (count) | what the wrong-target stops were near |", "| :--- | :--- | :--- | :--- |"]
    for lv in LEVELS:
        for m in METHODS:
            x = S["levels"].get(lv, {}).get(m)
            if x is None:
                continue
            e = "; ".join(f"{k} {v}" for k, v in sorted(x["failure_ends"].items(), key=lambda t: -t[1]))
            w = "; ".join(f"{k} {v}" for k, v in sorted(x["wrong_target_near"].items(), key=lambda t: -t[1]))
            t3.append(f"| {lv} | {m} | {e or 'none'} | {w or 'none'} |")
    (ROOT / f"tables/failures{tag}.md").write_text("\n".join(t3) + "\n")
    lr = [r for (s, m), r in R.items() if m == "learned" and r.get("learned")]
    q = defaultdict(lambda: [0, 0, 0, 0, 0])
    for r in lr:
        st = r["learned"]
        x = q[r["level"]]
        x[0] += len(st["qwen"])
        x[1] += sum(st["qwen"])
        x[2] += st["subgoals"]
        x[3] += st["fallback_subgoals"]
        x[4] += 1
    t4 = ["| level | episodes | Qwen questions | answered yes | model subgoals | coverage-order subgoals |", "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    for lv in LEVELS:
        if lv in q:
            x = q[lv]
            t4.append(f"| {lv} | {x[4]} | {x[0]} | {x[1]} | {x[2]} | {x[3]} |")
    qr = qwen_roles(R, runs)
    t4 += ["", "| level | Qwen asked about the target: yes of questions | asked about a distractor: yes of questions |",
           "| :--- | ---: | ---: |"]
    for lv in LEVELS:
        if lv in qr:
            t4.append(f"| {lv} | {qr[lv]['target'][1]} of {qr[lv]['target'][0]} | "
                      f"{qr[lv]['distractor'][1]} of {qr[lv]['distractor'][0]} |")
    S["qwen_roles"] = {lv: qr[lv] for lv in qr}
    tr = tracked(R, runs)
    t6 = ["| level | method | approached at the end: target | toolbox | distractor | no approach |",
          "| :--- | :--- | ---: | ---: | ---: | ---: |"]
    S["tracked"] = {}
    for lv in ("L2", "L3"):
        for m in METHODS:
            c = tr.get((lv, m))
            if c:
                S["tracked"][f"{lv} {m}"] = dict(c)
                t6.append(f"| {lv} | {m} | {c['target']} | {c['toolbox']} | {c['distractor']} | {c['no approach']} |")
    (ROOT / f"tables/tracked{tag}.md").write_text("\n".join(t6) + "\n")
    t7 = ["| level | method | predicted | measured [95% CI] | prediction inside the interval |",
          "| :--- | :--- | ---: | :--- | :--- |"]
    for lv in LEVELS:
        for i, m in enumerate(METHODS):
            x = S["levels"].get(lv, {}).get(m)
            if x:
                inside = "yes" if x["lo"] <= PRED[lv][i] <= x["hi"] else "no"
                t7.append(f"| {lv} | {m} | {PRED[lv][i]:.2f} | {x['p']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}] | {inside} |")
    (ROOT / f"tables/predictions{tag}.md").write_text("\n".join(t7) + "\n")
    S["pred_inside"] = sum(1 for line in t7[2:] if line.endswith("| yes |"))
    S["pred_total"] = len(t7) - 2
    (ROOT / f"tables/learned{tag}.md").write_text("\n".join(t4) + "\n")
    S["learned"] = {lv: q[lv] for lv in q}
    (ROOT / f"summary{tag}.json").write_text(json.dumps(S, indent=1))
    if not tag:
        figure(S)
    print("\n".join(t1))
    print()
    print("\n".join(t2))


def qwen_roles(R, runs):
    """For each Qwen question of the learned method: which chair was inside the box (the chair whose bearing from the
    camera is nearest the box center's bearing; 640-pixel-wide frame, 74.9 degree view) and the answer."""
    scenes = {s["id"]: s for s in json.loads((ROOT / "scenes.json").read_text())["scenes"]}
    f = 320 / math.tan(math.radians(74.9) / 2)
    out = defaultdict(lambda: {"target": [0, 0], "distractor": [0, 0]})     # role: [questions, yes]
    for (sc_id, m), r in R.items():
        if m != "learned" or not r["learned"]["qwen"]:
            continue
        sc = scenes[sc_id]
        for line in open(runs / "episodes" / r["id"] / "decisions.jsonl"):
            d = json.loads(line)
            if d["action"] != "ask":
                continue
            x, y, yaw = d["pose_odom"]
            cx, cy = x + 0.30 * math.cos(yaw), y + 0.30 * math.sin(yaw)
            bear = yaw + math.atan((320 - (d["box"][0] + d["box"][2]) / 2) / f)
            best = None
            for o in sc["objects"]:
                if o[0] != "chair":
                    continue
                e = abs((math.atan2(o[2] - cy, o[1] - cx) - bear + math.pi) % (2 * math.pi) - math.pi)
                if best is None or e < best[0]:
                    best = (e, o[4])
            out[r["level"]][best[1]][0] += 1
            out[r["level"]][best[1]][1] += bool(d["yes"])
    return out


PRED = {"L0": (0.85, 0.85, 0.85), "L1": (0.60, 0.65, 0.70), "L2": (0.30, 0.30, 0.40), "L3": (0.20, 0.20, 0.30)}
"""PREDICTIONS.md, fixed 09:25 CST before the first study episode (deterministic, probabilistic, learned)."""


def tracked(R, runs):
    """At L2 and L3, the object each method was approaching at the end: the scene object whose bearing from the
    camera is nearest the center of the box in the last approach record with a box."""
    scenes = {s["id"]: s for s in json.loads((ROOT / "scenes.json").read_text())["scenes"]}
    f = 320 / math.tan(math.radians(74.9) / 2)
    out = defaultdict(lambda: defaultdict(int))
    for (sc_id, m), r in R.items():
        if r["level"] not in ("L2", "L3") or r["outcome"] == "error":
            continue
        last = None
        for line in open(runs / "episodes" / r["id"] / "decisions.jsonl"):
            d = json.loads(line)
            if d["phase"] == "approach" and d.get("box"):
                last = d
        if last is None:
            out[(r["level"], m)]["no approach"] += 1
            continue
        x, y, yaw = last["pose_odom"]
        cx, cy = x + 0.30 * math.cos(yaw), y + 0.30 * math.sin(yaw)
        bear = yaw + math.atan((320 - (last["box"][0] + last["box"][2]) / 2) / f)
        o = min(scenes[sc_id]["objects"],
                key=lambda o: abs((math.atan2(o[2] - cy, o[1] - cx) - bear + math.pi) % (2 * math.pi) - math.pi))
        out[(r["level"], m)][o[4]] += 1
    return out


def figure(S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"deterministic": "#4e79a7", "probabilistic": "#f28e2b", "learned": "#59a14f"}
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    lv = [l for l in LEVELS if S["levels"].get(l)]
    x = np.arange(len(lv))
    for j, m in enumerate(METHODS):
        pts = [S["levels"][l].get(m) for l in lv]
        xs = [x[i] + (j - 1) * 0.12 for i, p in enumerate(pts) if p]
        ys = [p["p"] for p in pts if p]
        lo = [p["p"] - p["lo"] for p in pts if p]
        hi = [p["hi"] - p["p"] for p in pts if p]
        ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3, color=col[m], label=m, lw=1.6)
    ax.set_xticks(x)
    ax.set_xticklabels({"L0": "L0 easy", "L1": "L1 hidden", "L2": "L2 look-alikes\n+ relation",
                        "L3": "L3 hidden\n+ look-alikes + relation"}[l] for l in lv)
    ax.set_ylim(0, 1)
    ax.set_ylabel("success (95% Wilson interval)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Phase 2 simulation: success by level and method", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/success_by_level.png", dpi=140)


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:3])          # analyze.py [RUNS_DIR_NAME TAG], e.g. runs_nodec _nodec
