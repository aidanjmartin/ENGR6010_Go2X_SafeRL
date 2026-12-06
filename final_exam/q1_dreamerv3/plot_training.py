"""Training charts from a DreamerV3 run's metrics.jsonl (written by dreamerv3-torch's logger).

    python final_exam/q1_dreamerv3/plot_training.py runs/dreamer/go2_nav_s0/metrics.jsonl --out final_exam/q1_dreamerv3/results/s0

training_curve.png: episode return and success rate (moving average over 50 training episodes), with evaluation return.
world_model_losses.png: the world model's loss terms (LiDAR, goal and proprio reconstruction, reward, continue, KL).
"""
import argparse
import json
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def series(rows, key):
    pts = [(r["step"], r[key]) for r in rows if key in r]
    return (np.array([p[0] for p in pts]), np.array([p[1] for p in pts])) if pts else (np.array([]), np.array([]))


def smooth(y, n=50):
    if len(y) < n:
        return y
    return np.convolve(y, np.ones(n) / n, mode="valid")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("metrics")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = [json.loads(line) for line in open(a.metrics)]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    s, r = series(rows, "train_return")
    ax[0].plot(s, r, color="#b0c4de", lw=0.6, label="training episode")
    if len(r) >= 50:
        ax[0].plot(s[49:], smooth(r), color="#2f6db5", label="moving average, 50 episodes")
    se, re = series(rows, "eval_return")
    ax[0].plot(se, re, "o-", color="#c0392b", label="evaluation (20 episodes)")
    ax[0].set(xlabel="environment steps", ylabel="episode return", title="Return")
    ax[0].legend(fontsize=8)
    ss, succ = series([x for x in rows if "train_return" in x], "log_success")
    sc, coll = series([x for x in rows if "train_return" in x], "log_collision")
    if len(succ) >= 50:
        ax[1].plot(ss[49:], smooth(succ), color="#3a9e5c", label="success")
        ax[1].plot(sc[49:], smooth(coll), color="#c0392b", label="collision")
    ax[1].set(xlabel="environment steps", ylabel="rate (50-episode moving average)", title="Training episode outcomes",
              ylim=(0, 1))
    ax[1].legend(fontsize=8)
    for x in ax:
        x.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "training_curve.png", dpi=150)

    keys = ["lidar_loss", "goal_loss", "proprio_loss", "reward_loss", "cont_loss", "kl"]
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True)
    for k, x in zip(keys, ax.flat):
        s, v = series(rows, k)
        x.plot(s, v, lw=0.8)
        x.set_title(k)
        x.grid(alpha=0.3)
    for x in ax[1]:
        x.set_xlabel("environment steps")
    fig.suptitle("DreamerV3 world model loss terms")
    fig.tight_layout()
    fig.savefig(out / "world_model_losses.png", dpi=150)
    print("wrote", out / "training_curve.png", out / "world_model_losses.png")


if __name__ == "__main__":
    main()
