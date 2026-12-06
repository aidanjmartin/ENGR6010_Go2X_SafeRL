"""Test a DreamerV3 agent on real Go2 X walks (episodes from real_walks_to_replay.py), with no motion sent to the robot.

    python final_exam/q1_dreamerv3/eval_real.py --logdir runs/dreamer/go2_nav_s0 --real runs/dreamer/real_eps \
        --walks 20261206T011405Z 20261206T013716Z --out final_exam/q1_dreamerv3/results/real_s0

1. World model on real data: the model observes 5 real steps, then imagines 15 steps ahead on the commands actually
   sent, with no observations. LiDAR error (m) per imagination step, against repeating the last real scan, and next
   to the same measure on simulated evaluation episodes (from evaluate.py's rollouts) for the sim-to-real gap.
2. Actor in shadow: at every real step the agent's state is updated with the real observation and the real previous
   command, and its actor proposes a command (mode). Compared with the command the navigation stack sent: mean
   absolute difference per axis (normalized units) and how often the turn direction agrees when either turns.

Only the walks named by --walks are used, so a model fine-tuned on the other walks is tested on unseen ones.
"""
import argparse
import glob
import json
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import load_agent, openloop_error  # noqa: E402


def load_eps(pattern):
    eps = []
    for f in sorted(glob.glob(pattern)):
        with np.load(f) as d:
            eps.append({k: d[k] for k in ("lidar", "goal", "proprio", "action")})
    return eps


@torch.no_grad()
def shadow(agent, ep, device):
    wm, actor = agent._wm, agent._task_behavior.actor
    T = len(ep["action"])
    data = {"lidar": ep["lidar"], "goal": ep["goal"], "proprio": ep["proprio"], "image": np.zeros((T, 8, 8, 3), np.uint8),
            "is_first": np.r_[True, np.zeros(T - 1, bool)], "is_terminal": np.zeros(T, bool), "action": ep["action"]}
    data = wm.preprocess({k: v[None] for k, v in data.items()})
    embed = wm.encoder(data)
    latent, proposed = None, []
    prev = torch.zeros(1, 3, device=device)
    for t in range(T):
        latent, _ = wm.dynamics.obs_step(latent, prev, embed[:, t], data["is_first"][:, t])
        feat = wm.dynamics.get_feat(latent)
        proposed.append(actor(feat).mode()[0].clamp(-1, 1).cpu().numpy())
        prev = data["action"][:, t]
    return np.array(proposed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logdir", required=True)
    p.add_argument("--real", required=True, help="folder of real episodes (.npz)")
    p.add_argument("--walks", nargs="+", required=True, help="walk stamps to test on")
    p.add_argument("--sim-rollouts", default=None, help="evaluate.py rollouts folder, for the simulated comparison")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    agent, _ = load_agent(a.logdir, a.device)

    real = [e for w in a.walks for e in load_eps(f"{a.real}/real{w}-*.npz")]
    err_r, hold_r, n_r = openloop_error(agent, real, a.device)
    res = {"model": a.logdir, "walks": a.walks, "real_episodes": len(real), "real_steps": int(sum(len(e["action"]) for e in real)),
           "openloop_real": {"model_mae_m": err_r.tolist(), "hold_last_scan_mae_m": hold_r.tolist(), "windows": n_r}}
    if a.sim_rollouts:
        sim = load_eps(f"{a.sim_rollouts}/*.npz")
        err_s, hold_s, n_s = openloop_error(agent, sim, a.device)
        res["openloop_sim"] = {"model_mae_m": err_s.tolist(), "hold_last_scan_mae_m": hold_s.tolist(), "windows": n_s}

    diffs, turns = [], []
    for e in real:
        prop = shadow(agent, e, a.device)
        sent = e["action"]
        diffs.append(np.abs(prop - sent))
        turning = (np.abs(prop[:, 2]) > 0.1) | (np.abs(sent[:, 2]) > 0.1)
        turns.append(np.sign(prop[turning, 2]) == np.sign(sent[turning, 2]))
    diffs = np.concatenate(diffs)
    res["shadow"] = {"mean_abs_diff_normalized": dict(zip(("vx", "vy", "wz"), diffs.mean(0).round(3).tolist())),
                     "turn_direction_agreement": float(np.concatenate(turns).mean())}
    (out / "real_eval.json").write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    k = np.arange(1, len(err_r) + 1)
    ax.plot(k, err_r, "o-", color="#c0392b", label=f"world model, real walks ({n_r} windows)")
    ax.plot(k, hold_r, "s--", color="#c0392b", alpha=0.5, label="repeat last scan, real walks")
    if "openloop_sim" in res:
        ax.plot(k, res["openloop_sim"]["model_mae_m"], "o-", color="#2f6db5", label="world model, simulation")
        ax.plot(k, res["openloop_sim"]["hold_last_scan_mae_m"], "s--", color="#2f6db5", alpha=0.5, label="repeat last scan, simulation")
    ax.set(xlabel="imagination step (0.05 s each)", ylabel="mean LiDAR error (m)", title="Open-loop LiDAR prediction")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "openloop_real_vs_sim.png", dpi=150)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("openloop")}, indent=1))


if __name__ == "__main__":
    main()
