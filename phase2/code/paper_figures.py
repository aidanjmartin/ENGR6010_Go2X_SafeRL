"""Figures for the Phase 2 paper from the simulation study's summary.json (no rerun; plotting only), in the shared
method style (phase2/style.py): one color, marker, hatch and line style per method.

    python phase2/paper_figures.py
Writes building_sim/results/phase2/figures/fig_*.png.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402

ROOT = HERE.parent / "building_sim/results/phase2"
LEVELS = ["L0", "L1", "L2", "L3"]


def success(S):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, key, title in ((axs[0], "levels", "(a) success (stop within 0.65 m)"),
                           (axs[1], "strict", "(b) strict success (method stopped at the chair)")):
        for i, m in enumerate(style.METHODS):
            xs = np.arange(4) + (i - 1) * 0.08
            if key == "levels":
                d = [S["levels"][lv][m] for lv in LEVELS]
            else:
                d = [S["strict"][f"{lv} {m}"] for lv in LEVELS]
            p = np.array([v["p"] for v in d])
            lo = p - np.array([v["lo"] for v in d])
            hi = np.array([v["hi"] for v in d]) - p
            ax.errorbar(xs, p, yerr=[lo, hi], marker=style.MARKER[m], ls=style.LINE[m], color=style.COLOR[m],
                        capsize=2.5, lw=1.3, ms=5, mfc=style.COLOR[m], mec="black", mew=0.5, label=style.LABEL[m])
        ax.set_xticks(range(4), ["L0\neasy", "L1\nhidden", "L2\nlook-alikes\n+ relation", "L3\nhidden + L2"])
        ax.set_title(title)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", lw=0.3, alpha=0.6)
    axs[0].set_ylabel("rate (95% Wilson interval)")
    axs[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/fig_success.png")
    plt.close(fig)


def failures(S):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.1), sharey=True)
    w = 0.26
    for ax, key, title in ((axs[0], "wrong_target", "(a) wrong-target stops"),
                           (axs[1], "search_failure", "(b) search failures")):
        for i, m in enumerate(style.METHODS):
            ys = [S["levels"][lv][m][key] / S["levels"][lv][m]["n"] for lv in LEVELS]
            ax.bar(np.arange(4) + (i - 1) * w, ys, w, color=style.COLOR[m], hatch=style.HATCH[m],
                   edgecolor="black", lw=0.5, label=style.LABEL[m])
        ax.set_xticks(range(4), LEVELS)
        ax.set_title(title)
        ax.grid(axis="y", lw=0.3, alpha=0.6)
    axs[0].set_ylabel("fraction of episodes")
    axs[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/fig_failures.png")
    plt.close(fig)


def approached(S):
    cats = ["target", "toolbox", "distractor", "no approach"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.1), sharey=True)
    w = 0.26
    for ax, lv in zip(axs, ("L2", "L3")):
        for i, m in enumerate(style.METHODS):
            t = S["tracked"][f"{lv} {m}"]
            n = sum(t.values())
            ys = [t.get(c, 0) / n for c in cats]
            ax.bar(np.arange(4) + (i - 1) * w, ys, w, color=style.COLOR[m], hatch=style.HATCH[m],
                   edgecolor="black", lw=0.5, label=style.LABEL[m])
        ax.set_xticks(range(4), cats)
        ax.set_title(f"({'a' if lv == 'L2' else 'b'}) {lv}: object approached at the end")
        ax.grid(axis="y", lw=0.3, alpha=0.6)
    axs[0].set_ylabel("fraction of episodes")
    axs[0].legend(frameon=False, loc="upper center")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/fig_approached.png")
    plt.close(fig)


def timing(S):
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    w = 0.26
    for i, m in enumerate(style.METHODS):
        ys = [S["levels"][lv][m]["median_t_success"] for lv in LEVELS]
        ax.bar(np.arange(4) + (i - 1) * w, ys, w, color=style.COLOR[m], hatch=style.HATCH[m], edgecolor="black",
               lw=0.5, label=style.LABEL[m])
    ax.set_xticks(range(4), LEVELS)
    ax.set_ylabel("median time to success, s")
    ax.legend(frameon=False)
    ax.grid(axis="y", lw=0.3, alpha=0.6)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/fig_time.png")
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="white", ec="black", hatch=None, fs=6.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=fc, ec=ec, lw=0.8,
                                hatch=hatch))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6) if hatch else None)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="black"))


def pipeline():
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.0, 0.40, 0.12, 0.22, "typed\ninstruction,\ncamera,\nLiDAR", fs=6)
    box(ax, 0.155, 0.40, 0.115, 0.22, "OWLv2\nopen-\nvocabulary\ndetector", fs=6)
    arrow(ax, (0.13, 0.51), (0.16, 0.51))
    rows = [("deterministic", 0.72, "fixed scan points (1.5 m, 3.0 m)\nfull turn at each; first detection\nconfirmed twice"),
            ("probabilistic", 0.40, "belief map over the area; next view\nby expected detections per second;\npin when 0.9 of the mass is within 0.6 m"),
            ("learned", 0.08, "SmolVLA subgoal model on camera +\nLiDAR memory; Qwen3-VL-2B yes/no\ncheck of the relation")]
    for m, y, t in rows:
        box(ax, 0.30, y, 0.35, 0.24, f"{style.LABEL[m]}: " + t, fc=style.COLOR[m], hatch=style.HATCH[m], fs=5.6)
        arrow(ax, (0.27, 0.51), (0.31, y + 0.11))
        arrow(ax, (0.64, y + 0.11), (0.68, 0.51))
    box(ax, 0.68, 0.40, 0.15, 0.22, "shared approach:\nsteer on the box,\nstop at 0.35 m\nLiDAR clearance", fs=6)
    arrow(ax, (0.83, 0.51), (0.86, 0.51))
    box(ax, 0.86, 0.40, 0.14, 0.22, "Go2 X\nsport mode\n(0.3 m/s walk,\nturns in place)", fs=6)
    fig.savefig(ROOT / "figures/fig_pipeline.png", bbox_inches="tight")
    plt.close(fig)


def main():
    style.apply_rc()
    S = json.load(open(ROOT / "summary.json"))
    success(S)
    failures(S)
    approached(S)
    timing(S)
    pipeline()
    print("figures written to", ROOT / "figures")


if __name__ == "__main__":
    main()
