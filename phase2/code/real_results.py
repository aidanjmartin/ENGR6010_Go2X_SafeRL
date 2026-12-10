"""Real Go2 X runs of Phase 2: the run sheet, tables and figures, from the run folders and the outcome labels.

Inputs: building_sim/results/phase2/real_labels.csv (one row per real run: instruction kind, outcome, what the dog
stopped near, notes; labeled from the dog's last camera frame and its LiDAR clearance at the stop) and each run
folder under ~/robot-team-data/phase2/ (header.json, summary.json, battery.json, events).
Outputs: run_sheet.csv, tables/real_runs.md, tables/real_by_method.md, tables/real_by_kind.md,
figures/real_outcomes.png, figures/real_time.png. Counts only: fewer than 10 runs per cell, so no rates or tests.

    python phase2/real_results.py [--data ~/robot-team-data/phase2]
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402

OUT = HERE.parent / "building_sim/results/phase2"


def load(data, labels_csv):
    rows = []
    for lab in csv.DictReader(open(labels_csv)):
        run = Path(data) / lab["run_folder"]
        h = json.load(open(run / "header.json")) if (run / "header.json").exists() else {}
        s = json.load(open(run / "summary.json")) if (run / "summary.json").exists() else {}
        b = json.load(open(run / "battery.json")) if (run / "battery.json").exists() else {}
        sc = json.load(open(run / "score_auto.json")) if (run / "score_auto.json").exists() else {}
        name = lab["run_folder"]
        method = name.rsplit("_", 1)[1]
        rows.append({
            "run_folder": name, "method": method, "level_tag": name.split("_")[1],
            "start_utc": name[:16], "instruction_typed": h.get("typed_instruction") or h.get("instruction", ""),
            "instruction_kind": lab["instruction_kind"], "mapped_first": "yes" if s.get("map") else "no",
            "end_reason": (s.get("end_reason") or "").split(":")[0],
            "decisions": s.get("decisions"), "duration_s": s.get("duration_s"),
            "walked_m": sc.get("walked_m"),
            "final_clearance_m": None if s.get("final_clearance_m") in (None, float("inf")) else round(s["final_clearance_m"], 2),
            "outcome": lab["outcome"], "strict": "yes" if lab["outcome"] == "success" and "strict success" in lab["notes"]
            and "not a strict" not in lab["notes"] else "no",
            "stopped_near": lab["stopped_near"], "battery_pct": b.get("soc_first_pct"), "notes": lab["notes"],
            "map": s.get("map")})
    return rows


def write_sheet(rows):
    cols = ["run_folder", "method", "level_tag", "instruction_typed", "instruction_kind", "mapped_first", "end_reason",
            "decisions", "duration_s", "walked_m", "final_clearance_m", "outcome", "strict", "stopped_near",
            "battery_pct", "notes"]
    with open(OUT / "run_sheet.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def md_table(head, body):
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join(":---" for _ in head) + " |"]
    out += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in body]
    return "\n".join(out) + "\n"


def tables(rows):
    (OUT / "tables").mkdir(exist_ok=True)
    body = [[r["start_utc"][9:15], r["method"], r["instruction_typed"], r["instruction_kind"], r["outcome"],
             r["stopped_near"], r["duration_s"], r["decisions"]] for r in rows]
    (OUT / "tables/real_runs.md").write_text(md_table(
        ["start (UTC)", "method", "typed instruction", "kind", "outcome", "stopped near", "time, s", "decisions"], body))
    body = []
    for m in style.METHODS:
        c = Counter(r["outcome"] for r in rows if r["method"] == m)
        n = sum(c.values())
        strict = sum(1 for r in rows if r["method"] == m and r["strict"] == "yes")
        body.append([m, n] + [c.get(o, 0) for o in style.OUTCOMES] + [strict])
    (OUT / "tables/real_by_method.md").write_text(md_table(
        ["method", "runs"] + style.OUTCOMES + ["strict successes"], body))
    kinds = ["name", "attribute", "relation", "name (not a prop)", "name (no such object)"]
    body = []
    for k in kinds:
        row = [k]
        for m in style.METHODS:
            rr = [r for r in rows if r["method"] == m and r["instruction_kind"] == k
                  and r["outcome"] not in ("connection failure",)]
            row.append(f"{sum(r['outcome'] == 'success' for r in rr)} of {len(rr)}" if rr else "-")
        body.append(row)
    (OUT / "tables/real_by_kind.md").write_text(md_table(["instruction kind"] + style.METHODS, body))


def figures(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    style.apply_rc()
    (OUT / "figures").mkdir(exist_ok=True)
    # outcome counts per method: grouped bars, one color + hatch per method
    outs = [o for o in style.OUTCOMES if any(r["outcome"] == o for r in rows)]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    x = np.arange(len(outs))
    w = 0.26
    for i, m in enumerate(style.METHODS):
        c = Counter(r["outcome"] for r in rows if r["method"] == m)
        ys = [c.get(o, 0) for o in outs]
        ax.bar(x + (i - 1) * w, ys, w, color=style.COLOR[m], hatch=style.HATCH[m], edgecolor="black", lw=0.5,
               label=f"{style.LABEL[m]} ({sum(ys)} runs)")
    ax.set_xticks(x, [o.replace(" ", "\n") for o in outs], fontsize=6)
    ax.set_ylabel("runs")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "figures/real_outcomes.png")
    plt.close(fig)
    # time and walked distance of every run that moved, marker per method, filled = success
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for m in style.METHODS:
        for r in rows:
            if r["method"] != m or r["walked_m"] is None or r["duration_s"] is None:
                continue
            ok = r["outcome"] == "success"
            ax.scatter(r["duration_s"], r["walked_m"], marker=style.MARKER[m], s=28, lw=0.9,
                       facecolor=style.COLOR[m] if ok else "white", edgecolor=style.COLOR[m] if ok else "black"
                       if False else style.COLOR[m], zorder=3)
        ax.scatter([], [], marker=style.MARKER[m], color=style.COLOR[m], label=style.LABEL[m])
    ax.scatter([], [], marker="o", facecolor="gray", edgecolor="gray", label="filled: success")
    ax.scatter([], [], marker="o", facecolor="white", edgecolor="gray", label="open: failure")
    ax.set_xlabel("run time, s")
    ax.set_ylabel("distance walked, m")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "figures/real_time.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(Path.home() / "robot-team-data/phase2"))
    ap.add_argument("--labels", default=str(OUT / "real_labels.csv"))
    a = ap.parse_args()
    rows = load(a.data, a.labels)
    write_sheet(rows)
    tables(rows)
    figures(rows)
    print(len(rows), "runs;", dict(Counter((r["method"], r["outcome"]) for r in rows)))


if __name__ == "__main__":
    main()
