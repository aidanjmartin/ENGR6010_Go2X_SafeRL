"""Top-down drawing of Phase 2 scenes (floor map, start pose and view, objects), optionally with a dog path.

    ~/Go2X_Tello_Team/.venv/bin/python phase2/plot_scene.py SCENE_ID [SCENE_ID ...] --out FILE.png
"""
import argparse
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import p2world as W  # noqa: E402
from p2world import maps  # noqa: E402

COL = {"target": "#1f4fd8", "distractor": "#7fa0ff", "toolbox": "#c81e1e", "occluder": "#555555"}


def draw(ax, sc, path=None, title=None):
    fl = maps.floor(sc["floor"])
    room = next(x for x in fl.target_rooms() if x["id"] == sc["room"])
    rr, cc = fl.room_cells(room)
    P = fl.xy(rr, cc)
    x, y, yaw = sc["start"]
    pts = [np.array([x, y])] + [np.array(o[1:3]) for o in sc["objects"]] + ([np.asarray(path)[:, :2]] if path else [])
    pts = np.vstack([np.atleast_2d(p) for p in pts])
    lo, hi = pts.min(0) - 1.5, pts.max(0) + 1.5
    ext = [fl.origin[0], fl.origin[0] + fl.W * fl.res, fl.origin[1], fl.origin[1] + fl.H * fl.res]
    ax.imshow(fl.free, origin="lower", extent=ext, cmap="gray", vmin=-0.3, vmax=1.2)
    for o in sc["objects"]:
        L, Wd = W.FOOT[o[0]]
        c, s = math.cos(o[3]), math.sin(o[3])
        cor = np.array([[L / 2, Wd / 2], [-L / 2, Wd / 2], [-L / 2, -Wd / 2], [L / 2, -Wd / 2], [L / 2, Wd / 2]])
        pts = np.stack([o[1] + c * cor[:, 0] - s * cor[:, 1], o[2] + s * cor[:, 0] + c * cor[:, 1]], 1)
        ax.fill(pts[:, 0], pts[:, 1], color=COL[o[4]], alpha=0.9)
    hf = math.radians(W.HFOV_DEG) / 2
    cx, cy = x + 0.3 * math.cos(yaw), y + 0.3 * math.sin(yaw)
    for a in (yaw - hf, yaw + hf):
        ax.plot([cx, cx + 8 * math.cos(a)], [cy, cy + 8 * math.sin(a)], color="orange", lw=0.8)
    ax.arrow(x, y, 0.5 * math.cos(yaw), 0.5 * math.sin(yaw), width=0.08, color="green")
    if path is not None and len(path):
        p = np.asarray(path)
        ax.plot(p[:, 0], p[:, 1], color="purple", lw=1.2)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title or sc["id"], fontsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--scenes", default=str(W.TEAM / "building_sim/results/phase2/scenes.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sc = {s["id"]: s for s in json.load(open(a.scenes))["scenes"]}
    n = len(a.ids)
    fig, axs = plt.subplots(1, n, figsize=(3.2 * n, 3.4))
    for ax, i in zip(np.atleast_1d(axs), a.ids):
        draw(ax, sc[i])
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)


if __name__ == "__main__":
    main()
