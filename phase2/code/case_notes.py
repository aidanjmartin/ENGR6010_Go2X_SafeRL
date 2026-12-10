"""Case-note figure of one simulation episode: the top-down path beside three camera frames the method saw
(the first look, the frame of its commitment: the last confirmation or Qwen question, and the final stop).

    ~/Go2X_Tello_Team/.venv/bin/python phase2/case_notes.py EPISODE_ID [...]
Writes building_sim/results/phase2/figures/case_<EPISODE_ID>.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.image as mpimg  # noqa: E402

from plot_scene import draw  # noqa: E402

ROOT = Path.home() / "Go2X_Tello_Team/building_sim/results/phase2"


def frames(ep):
    recs = [json.loads(line) for line in open(ep / "decisions.jsonl")]
    have = [r for r in recs if (ep / "inputs" / f"step_{r['step']:03d}.jpg").exists()]
    if not have:
        return []
    first = have[0]
    commit = next((r for r in reversed(have) if r["action"] in ("ask", "confirm")), None)
    last = have[-1]
    out = [(first, "first look")]
    if commit is not None and commit["step"] not in (first["step"], last["step"]):
        q = ep / "qwen" / f"step_{commit['step']:03d}.jpg"
        lab = f"Qwen: {commit.get('answer')}" if commit["action"] == "ask" else "confirmed"
        out.append((commit, lab, q if q.exists() else None))
    out.append((last, "final"))
    return out


def main():
    sc = {s["id"]: s for s in json.loads((ROOT / "scenes.json").read_text())["scenes"]}
    for eid in sys.argv[1:]:
        r = json.loads((ROOT / "runs/results" / f"{eid}.json").read_text())
        ep = ROOT / "runs/episodes" / eid
        fr = frames(ep)
        fig, axs = plt.subplots(1, 1 + len(fr), figsize=(3.3 * (1 + len(fr)), 3.2),
                                gridspec_kw={"width_ratios": [1] + [1.25] * len(fr)})
        draw(axs[0], sc[r["scene"]], path=r["path"], title=f"{r['method']}: {r['outcome']}")
        for ax, f in zip(axs[1:], fr):
            rec, lab = f[0], f[1]
            img = f[2] if len(f) > 2 and f[2] is not None else ep / "inputs" / f"step_{rec['step']:03d}.jpg"
            ax.imshow(mpimg.imread(img))
            ax.set_title(f"t = {rec['t_s']:.0f} s, {lab}", fontsize=8)
            ax.axis("off")
        fig.suptitle(f"{eid}: {r['end_reason']}, target gap {r['target_gap_m']:.2f} m", fontsize=9)
        fig.tight_layout()
        (ROOT / "figures").mkdir(exist_ok=True)
        fig.savefig(ROOT / "figures" / f"case_{eid}.png", dpi=100)
        plt.close(fig)
        print("wrote", f"figures/case_{eid}.png")


if __name__ == "__main__":
    main()
