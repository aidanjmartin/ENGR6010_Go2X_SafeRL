"""Top-down drawings of simulation episodes: the scene and the dog's path (phase2/plot_scene.py), one panel each.

    ~/Go2X_Tello_Team/.venv/bin/python phase2/plot_episodes.py RUNS_DIR SCENES_JSON EPISODE_ID [...] --out FILE.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from plot_scene import draw  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("scenes")
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cols", type=int, default=4)
    a = ap.parse_args()
    sc = {s["id"]: s for s in json.load(open(a.scenes))["scenes"]}
    n = len(a.ids)
    cols = min(a.cols, n)
    rows = (n + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(3.3 * cols, 3.5 * rows), squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    for ax, i in zip(axs.ravel(), a.ids):
        r = json.load(open(Path(a.runs) / "results" / f"{i}.json"))
        draw(ax, sc[r["scene"]], path=r["path"],
             title=f"{r['scene']} {r['method'][:5]}\n{r['outcome']}: {r['end_reason'][:34]}")
    fig.tight_layout()
    fig.savefig(a.out, dpi=100)


if __name__ == "__main__":
    main()
