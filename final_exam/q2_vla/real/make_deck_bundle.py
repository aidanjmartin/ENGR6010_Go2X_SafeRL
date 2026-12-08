"""Collect everything a slide deck on Question 2 needs into one folder: numbers, charts, stills, videos, source text.

    cd ~/Go2X_Tello_Team && source .venv/bin/activate
    python ~/ENGR6010_Go2X_SafeRL_final_exam/final_exam/q2_vla/real/make_deck_bundle.py [--out ~/robot-team-data/deck_q2]

Reads (nothing is changed):
  - the real runs: every <data-dir>/<stamp>_search_<method> and <stamp>_vla_room folder whose header.json has a
    real dog (--dog wireless-*): header.json, summary.json, decisions.jsonl, inputs/, run_video.mp4, twin_video.mp4,
    the dog log's state.jsonl;
  - the simulation results: final_exam/q2_vla/results (heldout_summary.json, results.md, method.md, plots) and
    final_exam/q2_vla/videos (episodes.json and the held-out episode videos);
  - final_exam/q2_vla/README.md, real/RUNS.md, real/camera_hfov.json.
Writes to --out:
  README.md          what every file is, slide by slide, with the numbers and their sources
  facts.json         every number a slide may quote, each with the file it comes from
  runs.csv           one row per real attempt
  charts/*.png       charts (one fixed color per method: deterministic blue, probabilistic orange, SmolVLA aqua)
  media/<run>/       run_video.mp4, twin_video.mp4, stills (camera input at start and end, twin at 3 moments)
  sim/               simulation episode videos, a still from each, success and training-loss plots
  docs/              the source documents, copied
Success rule for the real runs (the user's): a search run ends "stopped at the chair"; a SmolVLA run ends "policy
chose stop" in front of the red target (both SmolVLA stops were checked on the images, real/RUNS.md).
"""
import argparse
import csv
import glob
import json
import math
import re
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

Q2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q2))
from twin_replay import load_states  # noqa: E402

# Reference palette, light mode (dataviz references/palette.md): slots 1-3 validate for all pairs; orange and aqua sit
# under 3:1 contrast on white, so every chart labels its marks directly.
COL = {"deterministic": "#257de0", "probabilistic": "#f47230", "SmolVLA": "#00b894"}
GRAY, INK, INK2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
METHODS = ["deterministic", "probabilistic", "SmolVLA"]
SIM_NAMES = {"search": "deterministic search", "vla": "SmolVLA", "expert": "privileged expert"}
SIM_COL = {"search": COL["deterministic"], "vla": COL["SmolVLA"], "expert": GRAY}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def method_of(header):
    m = header["args"].get("method")
    return m if m else "SmolVLA"


def load_runs(data_dir):
    runs = []
    for f in sorted(glob.glob(str(data_dir / "*" / "header.json"))):
        run = Path(f).parent
        h = json.loads(Path(f).read_text())
        if not str(h.get("args", {}).get("dog", "")).startswith("wireless"):
            continue
        s = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
        dec = [json.loads(x) for x in open(run / "decisions.jsonl")] if (run / "decisions.jsonl").exists() else []
        end = re.sub(r"(\d{1,3}\.){3}\d{1,3}", "<dog address>", s.get("end_reason", "no summary"))   # no addresses in the deck
        method = method_of(h)
        connected = not end.startswith("error") and len(dec) > 0
        walked = 0.0
        if dec:
            p0, p1 = dec[0]["pose_odom"], dec[-1]["pose_odom"]
            walked = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        moved = connected and (walked > 0.2 or any(d.get("moved_m") for d in dec))
        success = end in ("stopped at the chair", "policy chose stop")
        gap = next((d.get("chair_gap_m") for d in reversed(dec) if d.get("chair_gap_m") is not None), None)
        runs.append({"folder": run.name, "path": run, "stamp": run.name[:16], "method": method,
                     "target": h["args"].get("phrase") or "red chair (SmolVLA instruction)",
                     "end_reason": end, "steps": s.get("actions", 0), "wall_s": s.get("duration_s"),
                     "walked_m": round(walked, 2), "final_clearance_m": (round(dec[-1]["clearance_m"], 2)
                                                                         if dec and dec[-1].get("clearance_m") is not None
                                                                         and np.isfinite(dec[-1]["clearance_m"]) else None),
                     "chair_gap_m": gap if gap is None or np.isfinite(gap) else None,
                     "connected": connected, "moved": moved, "success": success, "decisions": dec,
                     "hfov": h["args"].get("hfov") or h["args"].get("real_hfov")})
    return runs


def still(video, frac, out):
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        return False
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(n - 1, int(n * frac))))
    ok, im = cap.read()
    if ok:
        cv2.imwrite(str(out), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return ok


# ---------------------------------------------------------------------------------------------------- charts
def chart_real_outcomes(runs, path):
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    style(ax)
    for i, m in enumerate(METHODS):
        rs = [r for r in runs if r["method"] == m]
        att, moved, succ = len(rs), sum(r["moved"] for r in rs), sum(r["success"] for r in rs)
        y = len(METHODS) - 1 - i
        ax.barh(y, moved, height=0.55, color="white", edgecolor=COL[m], linewidth=2)
        ax.barh(y, succ, height=0.55, color=COL[m])
        ax.text(moved + 0.15, y, f"{succ} of {moved} runs that moved reached the target ({att} attempts)",
                va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(METHODS)), METHODS[::-1], color=INK, fontsize=11)
    ax.set_xlabel("runs", color=INK2)
    ax.set_xlim(0, max(sum(r["moved"] for r in runs if r["method"] == m) for m in METHODS) + 3.2)
    ax.set_xticks(range(0, max(sum(r["moved"] for r in runs if r["method"] == m) for m in METHODS) + 1))
    ax.set_title("Real Go2 X: runs that moved (outline) and reached the target (filled)", loc="left", color=INK, fontsize=12)
    save(fig, path)


def chart_time(runs, path):
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    style(ax)
    for i, m in enumerate(METHODS):
        ts = [r["wall_s"] for r in runs if r["method"] == m and r["success"]]
        y = len(METHODS) - 1 - i
        ax.scatter(ts, [y] * len(ts), s=70, color=COL[m], edgecolor="white", linewidth=2, zorder=3)
        if ts:
            ax.text(max(ts) + 2, y, ", ".join(f"{t:.1f} s" for t in sorted(ts)), va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(METHODS)), METHODS[::-1], color=INK, fontsize=11)
    ax.set_ylim(-0.6, len(METHODS) - 0.3)
    ax.set_xlim(0, max(r["wall_s"] for r in runs if r["success"]) + 22)
    ax.set_xlabel("wall time from start to stop, s (successful runs)", color=INK2)
    ax.set_title("Real Go2 X: time to reach the target", loc="left", color=INK, fontsize=12)
    save(fig, path)


def chart_trails(runs, path):
    moved = [r for r in runs if r["moved"]]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.2), sharex=True, sharey=True)
    for ax, m in zip(axes, METHODS):
        style(ax)
        ax.grid(axis="both", color=GRID, linewidth=0.8)
        for r in [r for r in moved if r["method"] == m]:
            S = load_states(r["path"])
            if S is None or len(S) < 2:
                S = np.array([[d["t_mono_ns"], *d["pose_odom"][:3]] for d in r["decisions"]], float)
            t0, t1 = r["decisions"][0]["t_mono_ns"], r["decisions"][-1]["t_mono_ns"]
            S = S[(S[:, 0] >= t0) & (S[:, 0] <= t1)]
            if len(S) < 2:
                continue
            x0, y0, yaw0 = S[0, 1:]
            c, s = math.cos(yaw0), math.sin(yaw0)
            dx, dy = S[:, 1] - x0, S[:, 2] - y0
            fwd, left = c * dx + s * dy, -s * dx + c * dy
            ax.plot(-left, fwd, color=COL[m], linewidth=2, linestyle="-" if r["success"] else (0, (4, 3)))
            ax.scatter([-left[-1]], [fwd[-1]], s=60, color=COL[m] if r["success"] else "white",
                       edgecolor=COL[m], linewidth=2, zorder=3)
            ax.text(-left[-1] + 0.12, fwd[-1], r["stamp"][9:15], fontsize=8, color=INK2, va="center")
        ax.scatter([0], [0], marker="^", s=70, color=INK, zorder=3)
        ax.set_title(m, color=INK, fontsize=11, loc="left")
        ax.set_aspect("equal")
        ax.set_xlabel("right of the start heading, m", color=INK2, fontsize=9)
    axes[0].set_ylabel("ahead of the start, m", color=INK2, fontsize=9)
    fig.suptitle("Real Go2 X paths from odometry (triangle: start; filled end: reached the target; dashed: did not)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    save(fig, path)


def chart_scores(runs, path):
    rs = [r for r in runs if r["method"] in ("deterministic", "probabilistic") and r["moved"]]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for r in rs:
        pts = [(d["t_s"], d["score"]) for d in r["decisions"] if d.get("score") is not None]
        if not pts:
            continue
        t, sc = (np.array(v, float) for v in zip(*pts))
        brk = np.nonzero(np.diff(t) > 2.0)[0]               # no line across gaps without a detection
        t, sc = np.insert(t, brk + 1, np.nan), np.insert(sc, brk + 1, np.nan)
        ax.plot(t, sc, color=COL[r["method"]], linewidth=2, marker="o", markersize=4,
                linestyle="-" if r["success"] else (0, (4, 3)),
                label=f"{r['method']} {r['stamp'][9:15]}" + ("" if r["success"] else " (logged blocked)"))
    ax.axhline(0.20, color=GRAY, linewidth=1, linestyle=(0, (2, 2)))
    ax.text(ax.get_xlim()[1], 0.215, "detection threshold 0.20 (SafeRL config/tags.yaml)", fontsize=8, color=INK2,
            ha="right")
    ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=2)
    ax.set_ylim(0, 0.75)
    ax.set_xlabel("time since start, s", color=INK2)
    ax.set_ylabel("OWLv2 score, target chair", color=INK2)
    ax.set_title("Detector confidence on the real camera during the search runs", loc="left", color=INK, fontsize=12)
    save(fig, path)


def chart_actions(runs, readme_mix, path):
    acts = ["forward", "left", "right", "stop"]
    vla = [r for r in runs if r["method"] == "SmolVLA" and r["connected"]]
    counts = {a: sum(1 for r in vla for d in r["decisions"] if d["action"] == a) for a in acts}
    n = sum(counts.values())
    real = [100 * counts[a] / n for a in acts]
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    style(ax)
    y = np.arange(len(acts))[::-1]
    ax.barh(y + 0.18, [readme_mix[a] for a in acts], height=0.34, color=GRAY)
    ax.barh(y - 0.18, real, height=0.34, color=COL["SmolVLA"])
    for yy, a, rv in zip(y, acts, real):
        ax.text(readme_mix[a] + 1, yy + 0.18, f"{readme_mix[a]}% training data", va="center", fontsize=9, color=INK)
        ax.text(rv + 1, yy - 0.18, f"{rv:.0f}% real runs ({counts[a]} of {n})", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, acts, color=INK, fontsize=11)
    ax.set_xlim(0, 105)
    ax.set_xlabel("share of actions, %", color=INK2)
    ax.set_title("SmolVLA: actions in the expert training data vs. on the real dog", loc="left", color=INK, fontsize=12)
    save(fig, path)
    return counts, n


def chart_sim(summary, path):
    rows = [r for r in summary["rows"] if r[1].startswith("all held-out")]
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    style(ax)
    order = ["search", "vla", "expert"]
    for i, k in enumerate(order):
        r = next(x for x in rows if x[0] == k)
        y = len(order) - 1 - i
        ax.plot([r[5], r[6]], [y, y], color=SIM_COL[k], linewidth=2)
        ax.scatter([r[4]], [y], s=80, color=SIM_COL[k], edgecolor="white", linewidth=2, zorder=3)
        ax.text(r[6] + 0.01, y, f"{r[4]:.3f}  ({r[3]} of {r[2]} episodes)", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(order)), [SIM_NAMES[k] for k in order][::-1], color=INK, fontsize=11)
    ax.set_xlim(0.6, 1.12)
    ax.set_xlabel("success on 41 held-out rooms, with Wilson 95% interval", color=INK2)
    ax.set_title("Simulation: held-out success", loc="left", color=INK, fontsize=12)
    save(fig, path)
    return rows


# ---------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path.home() / "robot-team-data" / "vla_room"))
    ap.add_argument("--out", default=str(Path.home() / "robot-team-data" / "deck_q2"))
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    for sub in ("charts", "media", "sim", "docs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    runs = load_runs(Path(a.data_dir).expanduser())
    facts = {}

    def fact(key, value, source):
        facts[key] = {"value": value, "source": source}

    # ---- runs table
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "method", "target", "end_reason", "steps", "wall_s", "walked_m", "final_clearance_m",
                    "chair_gap_m", "connected", "moved", "success"])
        for r in runs:
            w.writerow([r["folder"], r["method"], r["target"], r["end_reason"], r["steps"], r["wall_s"], r["walked_m"],
                        r["final_clearance_m"], r["chair_gap_m"], r["connected"], r["moved"], r["success"]])
    src = "runs.csv (from each run's summary.json and decisions.jsonl)"
    fact("real_attempts", len(runs), src)
    fact("real_connection_failures", sum(not r["connected"] for r in runs), src)
    for m in METHODS:
        rs = [r for r in runs if r["method"] == m]
        fact(f"{m}_attempts", len(rs), src)
        fact(f"{m}_moved", sum(r["moved"] for r in rs), src)
        fact(f"{m}_successes", sum(r["success"] for r in rs), src)
        ok = [r for r in rs if r["success"]]
        fact(f"{m}_success_wall_s", [r["wall_s"] for r in ok], src)
        fact(f"{m}_success_walked_m", [r["walked_m"] for r in ok], src)
        fact(f"{m}_success_final_clearance_m", [r["final_clearance_m"] for r in ok], src)

    # ---- charts
    chart_real_outcomes(runs, out / "charts" / "real_outcomes_by_method.png")
    chart_time(runs, out / "charts" / "real_time_to_target.png")
    chart_trails(runs, out / "charts" / "real_paths.png")
    chart_scores(runs, out / "charts" / "real_detector_scores.png")
    readme_mix = {"forward": 67, "left": 16, "right": 11, "stop": 7}       # final_exam/q2_vla/README.md, Training data
    counts, n = chart_actions(runs, readme_mix, out / "charts" / "smolvla_action_mix.png")
    fact("smolvla_real_action_counts", counts, src)
    fact("smolvla_training_action_mix_pct", readme_mix, "final_exam/q2_vla/README.md (Training data)")
    summary = json.loads((Q2 / "results" / "heldout_summary.json").read_text())
    for r in chart_sim(summary, out / "charts" / "sim_heldout_success.png"):
        fact(f"sim_{r[0]}_heldout_success", {"rate": round(r[4], 3), "successes": r[3], "episodes": r[2],
                                             "wilson95": [round(r[5], 3), round(r[6], 3)]},
             "final_exam/q2_vla/results/heldout_summary.json")
    hf = json.loads((Q2 / "real" / "camera_hfov.json").read_text())
    fact("camera_hfov_deg", hf["hfov_deg"], "final_exam/q2_vla/real/camera_hfov.json (measure_hfov.py)")
    fact("camera_focal_px", hf["f_px"], "final_exam/q2_vla/real/camera_hfov.json")
    fact("camera_hfov_pairs", hf["pairs"], "final_exam/q2_vla/real/camera_hfov.json")
    di = json.loads((Q2 / "results" / "dataset_info.json").read_text())
    fact("dataset_frames", di.get("frames"), "final_exam/q2_vla/results/dataset_info.json")
    fact("dataset_episodes", di.get("episodes"), "final_exam/q2_vla/results/dataset_info.json")

    # ---- media per real run that connected
    for r in runs:
        if not r["connected"]:
            continue
        d = out / "media" / r["folder"]
        d.mkdir(exist_ok=True)
        for v in ("run_video.mp4", "twin_video.mp4"):
            if (r["path"] / v).exists():
                shutil.copy2(r["path"] / v, d / v)
        ins = sorted((r["path"] / "inputs").glob("step_*.jpg"))
        if ins:
            shutil.copy2(ins[0], d / "camera_input_first.jpg")
            shutil.copy2(ins[-1], d / "camera_input_last.jpg")
        if (r["path"] / "twin_video.mp4").exists():
            for k, frac in (("start", 0.05), ("middle", 0.5), ("end", 0.85)):
                still(r["path"] / "twin_video.mp4", frac, d / f"twin_{k}.jpg")

    # ---- simulation
    shutil.copy2(Q2 / "results" / "success_heldout.png", out / "sim" / "success_heldout_original.png")
    shutil.copy2(Q2 / "results" / "train_loss.png", out / "sim" / "train_loss.png")
    shutil.copy2(Q2 / "videos" / "episodes.json", out / "sim" / "episodes.json")
    for v in sorted((Q2 / "videos").glob("*.mp4")):
        shutil.copy2(v, out / "sim" / v.name)
        still(v, 0.6, out / "sim" / (v.stem + "_still.jpg"))

    # ---- documents
    for p in (Q2 / "README.md", Q2 / "results" / "results.md", Q2 / "results" / "method.md", Q2 / "real" / "RUNS.md",
              Q2 / "real" / "camera_hfov.json"):
        shutil.copy2(p, out / "docs" / p.name)
    (out / "facts.json").write_text(json.dumps(facts, indent=1))

    # ---- README
    media = sorted(p.name for p in (out / "media").iterdir())
    lines = ["# Question 2 deck bundle", "",
             "Made by final_exam/q2_vla/real/make_deck_bundle.py. Every number is in facts.json with its source file.", "",
             "## Files", "",
             "| file | what it is |", "| :--- | :--- |",
             "| facts.json | every quotable number, each with its source file |",
             "| runs.csv | one row per real attempt (method, end, steps, wall time, distance, clearance, success) |",
             "| charts/real_outcomes_by_method.png | real runs that moved and reached the target, per method |",
             "| charts/real_time_to_target.png | wall time of each successful real run |",
             "| charts/real_paths.png | top-down odometry paths of every real run that moved, one panel per method |",
             "| charts/real_detector_scores.png | OWLv2 confidence over time in the real search runs |",
             "| charts/smolvla_action_mix.png | SmolVLA action shares: expert training data vs real runs |",
             "| charts/sim_heldout_success.png | simulation held-out success with 95% intervals |",
             "| sim/*.mp4, sim/*_still.jpg | simulation episodes (camera image the model saw beside a map) and a still each |",
             "| sim/episodes.json | each simulation video's outcome |",
             "| sim/train_loss.png, sim/success_heldout_original.png | the original result plots |",
             "| media/<run>/run_video.mp4 | real camera with each decision overlaid |",
             "| media/<run>/twin_video.mp4 | real camera beside the 2D digital twin from the logs |",
             "| media/<run>/camera_input_first.jpg, camera_input_last.jpg | the first and last image the detector or model received |",
             "| media/<run>/twin_start.jpg, twin_middle.jpg, twin_end.jpg | stills from the twin video |",
             "| docs/ | README.md, results.md, method.md, RUNS.md, camera_hfov.json |", "",
             "## Real runs with media", ""] + [f"- {m}" for m in media] + [
             "", "Colors: deterministic #257de0, probabilistic #f47230, SmolVLA #00b894, reference/expert #9c9c9c.", ""]
    (out / "README.md").write_text("\n".join(lines))
    print(f"wrote {out}: {len(runs)} real attempts, {len(media)} with media, {len(facts)} facts")


if __name__ == "__main__":
    main()
