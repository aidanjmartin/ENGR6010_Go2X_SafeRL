"""LaTeX tables for the Phase 2 paper, converted from the result files (tables/*.md, summary.json, latency.json,
run_sheet.csv) so every number in the paper traces to a file. Also the real-run figure (map + last frames).

    python phase2/paper_tables.py
Writes building_sim/results/phase2/paper/tables/*.tex and paper/figs/fig_real_runs.png.
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402

ROOT = HERE.parent / "building_sim/results/phase2"
PAPER = ROOT / "paper"
DATA = Path.home() / "robot-team-data/phase2"


def esc(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("$", r"\$"), ("~", r"\textasciitilde{}")):
        s = s.replace(a, b)
    return s.replace("[", "{[}").replace("]", "{]}")


def read_md(name):
    lines = [l.strip() for l in open(ROOT / "tables" / name) if l.strip().startswith("|")]
    rows = [[c.strip() for c in l.strip("|").split("|")] for l in lines]
    return rows[0], rows[2:]


def tex_table(path, head, body, align, caption, label, wide=False, size=r"\footnotesize", colsep="4pt"):
    env = "table*" if wide else "table"
    out = [rf"\begin{{{env}}}[t]", r"\centering", size, rf"\setlength{{\tabcolsep}}{{{colsep}}}",
           rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
           " & ".join(rf"\textbf{{{h if h.startswith(chr(92)) else esc(h)}}}" for h in head) + r" \\", r"\midrule"]
    prev = None
    for r in body:
        if prev is not None and r[0] != prev and r[0] != "":
            out.append(r"\addlinespace[2pt]")
        prev = r[0] if r[0] != "" else prev
        out.append(" & ".join(c if str(c).startswith("\\") else esc(c) for c in r) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}", ""]
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER / "tables" / path).write_text("\n".join(out))


def mname(m):
    m = m.strip()
    return m if m not in style.METHODS else rf"\m{m[:3]}{{}}"


def main():
    S = json.load(open(ROOT / "summary.json"))
    # Table: success, failure kinds, time (simulation)
    h, b = read_md("success.md")
    body = [[r[0], mname(r[1]), r[2], r[3], r[4], r[5], r[7], r[8], r[9]] for r in b]
    tex_table("tab_success.tex", ["level", "method", "n", "success [95% CI]", "wrong target", "search failure",
                                  "claimed and right", "median time, s", "median decisions"], body,
              "llrlrrrrr", "Simulation: success (front of the dog within 0.65 m of the target), failure kinds as "
              "fractions of the episodes, successes in which the method itself stopped at the chair (claimed and "
              "right), and median time and decisions of the successes. 38 held-out rooms; 152 scenes per method at "
              "L0 to L2 and 190 at L3 (seeds 0 to 3, and seed 4 at L3). Source: \\texttt{tables/success.md}.",
              "tab:success", wide=True)
    # Table: paired differences
    h, b = read_md("paired.md")
    body = [[r[0], r[1], r[2], r[3], r[4], r[5]] for r in b]
    tex_table("tab_paired.tex", ["level", "comparison", "scenes", "difference [95% CI]", "only first", "only second"],
              body, "llrlrr", "Simulation: paired differences in success between methods on the same scenes, with "
              "95\\% bootstrap intervals over rooms (2,000 resamples). Source: \\texttt{tables/paired.md}.",
              "tab:paired", wide=True)
    # Table: strict success
    h, b = read_md("strict.md")
    body = [[r[0], mname(r[1]), r[2]] for r in b if r[1]]
    tex_table("tab_strict.tex", ["level", "method", "strict success [95% CI]"], body, "lll",
              "Simulation: strict success (a success in which the method itself ended with ``stopped at the "
              "chair''), same episodes as Table~\\ref{tab:success}. Source: \\texttt{tables/strict.md}.",
              "tab:strict")
    # Table: Qwen answers
    q = S["qwen_roles"]
    lr = S["learned"]
    body = []
    for lv in ("L2", "L3"):
        body.append([lv, str(lr[lv][4]), str(lr[lv][0]), str(lr[lv][1]), f"{q[lv]['target'][1]} of {q[lv]['target'][0]}",
                     f"{q[lv]['distractor'][1]} of {q[lv]['distractor'][0]}"])
    tex_table("tab_qwen.tex", ["level", "episodes", "questions", "yes", "yes: target", "yes: distractor"], body,
              "lrrrrr", "Simulation: the learned method's Qwen3-VL-2B relation check. Questions asked, ``yes'' "
              "answers, and ``yes'' answers when the candidate chair was the target or a look-alike distractor. "
              "Source: \\texttt{summary.json} (\\texttt{qwen\\_roles}, \\texttt{learned}).", "tab:qwen")
    # Table: no decision limit
    h, b = read_md("nodec.md")
    body = [[r[0], mname(r[1]), r[2], r[3], r[4], r[5], r[6]] for r in b]
    tex_table("tab_nodec.tex", ["level", "method", "scenes", "60 decisions", "no limit", "difference", "time-limit ends"],
              body, "llrlllr", "Simulation, secondary analysis: success [95\\% CI] with the 60-decision limit and "
              "without it (240~s only), seed-0 L1 and L3 scenes. Source: \\texttt{tables/nodec.md}.", "tab:nodec",
              wide=True)
    # Table: predictions
    h, b = read_md("predictions.md")
    body = [[r[0], mname(r[1]), r[2], r[3], r[4]] for r in b]
    tex_table("tab_pred.tex", ["level", "method", "predicted", "measured [95% CI]", "inside"], body, "llrll",
              "Predictions written before the first study episode (\\texttt{PREDICTIONS.md}) against the measured "
              "success. Source: \\texttt{tables/predictions.md}.", "tab:pred")
    # Table: latency
    L = json.load(open(ROOT / "latency.json"))
    body = [["OWLv2, one 1280x720 frame", f"{L['owl_per_frame']['median_ms']:.0f}",
             f"{L['owl_per_frame']['p90_ms']:.0f}", str(L['owl_per_frame']['n'])],
            ["SmolVLA subgoal", f"{L['subgoal_request']['median_ms']:.0f}",
             f"{L['subgoal_request']['p90_ms']:.0f}", str(L['subgoal_request']['n'])],
            ["Qwen3-VL-2B yes/no", f"{L['qwen_request']['median_ms']:.0f}",
             f"{L['qwen_request']['p90_ms']:.0f}", str(L['qwen_request']['n'])]]
    tex_table("tab_latency.tex", ["model call", "median ms", "p90 ms", "calls"], body, "lrrr",
              "Model latency on the lab computer's GPU on frames of a recorded real walk (Dec 8). Source: "
              "\\texttt{latency.json}.", "tab:latency")
    # Real runs: by method, by kind, every run
    h, b = read_md("real_by_method.md")
    body = [[mname(r[0])] + r[1:] for r in b]
    tex_table("tab_real_method.tex", ["method", "runs", "success", "wrong target", "blocked", "search fail.",
                                      "software fail.", "link fail.", "strict"], body, "lrrrrrrrr",
              "Real Go2 X runs on Dec 10, 2026, by outcome (counts; fewer than 10 runs per method, so no rates or "
              "tests). Labels from the dog's last camera frame and its LiDAR clearance at the stop. Source: "
              "\\texttt{run\\_sheet.csv}, \\texttt{real\\_labels.csv}.", "tab:realmethod", wide=True)
    h, b = read_md("real_by_kind.md")
    body = [[r[0]] + r[1:] for r in b]
    tex_table("tab_real_kind.tex", ["instruction kind", r"\mdet{}", r"\mpro{}", r"\mlea{}"], body, "llll",
              "Real runs: successes of runs that started, by the kind of typed instruction. Source: "
              "\\texttt{tables/real\\_by\\_kind.md}.", "tab:realkind")
    rows = list(csv.DictReader(open(ROOT / "run_sheet.csv")))
    body = []
    for r in rows:
        body.append([r["run_folder"][9:15], mname(r["method"]), r["instruction_typed"][:58], r["instruction_kind"],
                     r["outcome"], r["stopped_near"][:46], r["duration_s"] or "", r["walked_m"] or ""])
    tex_table("tab_real_runs.tex", ["UTC", "method", "typed instruction", "kind", "outcome", "stopped near", "s", "m"],
              body, "llp{4.9cm}llp{4.1cm}rr", "Every real run on Dec 10, 2026, in order. Time: run time; m: distance "
              "walked (LiDAR odometry). Run folders: \\texttt{\\textasciitilde/robot-team-data/phase2/20261210T<UTC>Z\\_*}.",
              "tab:realruns", wide=True, size=r"\scriptsize", colsep="3pt")
    # Dec 8 runs (counts from RUNS.md)
    body = [[r"\mdet{}", "10", "1", "6", "3"], [r"\mpro{}", "3", "2", "0", "1"],
            ["SmolVLA mid-level", "3", "2", "1", "0"]]
    tex_table("tab_dec8.tex", ["method", "runs", "success", "other fail.", "link fail."], body, "lrrrr",
              "Earlier real runs (Dec 8, 2026): one blue chair in a corridor, no look-alikes (counts). Source: "
              "\\texttt{final\\_exam/q2\\_vla/real/RUNS.md}.", "tab:dec8")
    real_fig()


def real_fig():
    import cv2
    import numpy as np
    labs = {r["run_folder"]: r for r in csv.DictReader(open(ROOT / "real_labels.csv"))}
    picks = ["20261210T223232Z_L1_t4_deterministic", "20261210T224329Z_L2_t4_deterministic",
             "20261210T213712Z_L2_t1_probabilistic", "20261210T224125Z_L1_t8_probabilistic",
             "20261210T223845Z_L1_t3_learned", "20261210T224540Z_L2_t2_learned"]
    tiles = []
    for p in picks:
        m = p.rsplit("_", 1)[1]
        import imageio.v3 as iio
        for fr in iio.imiter(DATA / p / "record/camera.mp4", plugin="pyav"):
            pass
        img = np.ascontiguousarray(fr[:, :, ::-1])
        img = cv2.resize(img, (640, 360))
        cv2.rectangle(img, (0, 0), (639, 359), style.BGR[m], 12)
        lab = labs[p]
        oc = style.OUTCOME_BGR[lab["outcome"]]
        h = json.load(open(DATA / p / "header.json"))
        instr = h.get("typed_instruction") or h.get("instruction")
        cv2.rectangle(img, (6, 6), (634, 70), (0, 0, 0), -1)
        cv2.putText(img, f"{style.LABEL[m]}: {lab['outcome']}", (16, 34), cv2.FONT_HERSHEY_DUPLEX, 0.85, oc, 2,
                    cv2.LINE_AA)
        cv2.putText(img, '"' + instr[:52] + '"', (16, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
        tiles.append(img)
    sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, 6, 2)])
    grid = cv2.imread(str(DATA / "20261210T222839Z_L1_t4_probabilistic/map/grid.png"))
    gh = sheet.shape[0]
    grid = cv2.resize(grid, (int(grid.shape[1] * gh / grid.shape[0]), gh))
    out = np.hstack([grid, np.full((gh, 10, 3), 255, np.uint8), sheet])
    (PAPER / "figs").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(PAPER / "figs/fig_real_runs.png"), out)


if __name__ == "__main__":
    main()
