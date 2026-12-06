"""Evaluate a trained DreamerV3 agent on fixed Go2 X navigation scenes, against two baselines, and measure how well its
world model predicts LiDAR when it imagines ahead without new observations.

    python final_exam/q1_dreamerv3/evaluate.py --logdir runs/dreamer/go2_nav_s0 --episodes 100 --out final_exam/q1_dreamerv3/results

Policies, all on the same scenes (scene i of a family is the same for every policy):
  dreamer     the trained actor, mode of its action distribution (deterministic)
  go_to_goal  Phase 1 proportional go-to-goal controller with no obstacle awareness (go2x.sim.baselines)
  random      uniform random velocity commands (the prefill policy)

Outputs in --out:
  eval.json, eval.md          success, collision and timeout rates and mean time to goal, per family and overall
  openloop.json, openloop.png LiDAR prediction error (metres) versus imagination step: the world model observes 5 real
                              steps, then rolls forward 15 steps on the actions actually taken, with no observations;
                              compared with simply repeating the last observed scan
  rollouts/*.npz              poses, actions and LiDAR of the first 3 DreamerV3 episodes per family (for videos)
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_dreamer import load_config, make_env, default_mlp_device  # noqa: E402  (also sets sys.path)

import dreamer  # noqa: E402
import tools  # noqa: E402

from go2_dreamer_env import Go2DreamerEnv  # noqa: E402
from go2x.sim.baselines import GoToGoalPolicy, RandomPolicy  # noqa: E402
from scenes_dr import FAMILIES  # noqa: E402

KEYS = ("lidar", "goal", "proprio", "image", "is_first", "is_terminal")


def load_agent(logdir, device):
    cfg_args = ["--configs", "go2_nav", "--logdir", str(logdir), "--device", device]
    config = load_config(cfg_args)
    if not device.startswith("cuda"):
        default_mlp_device(device)
    config.num_actions = 3
    probe = Go2DreamerEnv(seed=0)
    logger = tools.Logger(pathlib.Path("/tmp/dreamer_eval_logs"), 0)
    agent = dreamer.Dreamer(probe.observation_space, probe.action_space, config, logger, None).to(device)
    ckpt = torch.load(pathlib.Path(logdir) / "latest.pt", map_location=device, weights_only=False)
    agent.load_state_dict(ckpt["agent_state_dict"])
    agent.eval()
    agent.requires_grad_(False)
    return agent, config


class DreamerPolicy:
    def __init__(self, agent):
        self.agent = agent
        self.state = None

    def reset(self):
        self.state = None

    def __call__(self, obs, env):
        batch = {k: np.asarray(obs[k])[None] for k in KEYS}
        with torch.no_grad():
            out, self.state = self.agent(batch, np.array([obs["is_first"]]), self.state, training=False)
        return out["action"][0].cpu().numpy()


def run_episode(policy, seed, family):
    weights = [1.0 if f == family else 0.0 for f in FAMILIES]
    env = Go2DreamerEnv(seed=seed, dr={"family_weights": weights})
    obs = env.reset()
    if hasattr(policy, "reset"):
        policy.reset()
    rec = {k: [] for k in ("lidar", "goal", "proprio", "action", "pose")}
    done, info, ret = False, {}, 0.0
    while not done:
        a = np.clip(policy(obs, env.env), -1, 1)
        for k in ("lidar", "goal", "proprio"):
            rec[k].append(obs[k])
        rec["action"].append(a)
        rec["pose"].append(env.env.dynamics.pose.copy())
        obs, r, done, info = env.step(a)
        ret += r
    outcome = "success" if info["is_success"] else "collision" if info["collision"] else "timeout"
    scene = env.env.scene
    meta = {"outcome": outcome, "return": ret, "time_s": info["time_s"], "family": family, "seed": seed,
            "scene": {"width": scene.width, "depth": scene.depth, "boxes": scene.boxes.tolist(),
                      "cylinders": scene.cylinders.tolist(), "goal": scene.goal.tolist()}}
    return meta, {k: np.asarray(v, np.float32) for k, v in rec.items()}


def summarize(rows):
    out = {}
    for fam in (*FAMILIES, "all"):
        r = [x for x in rows if fam == "all" or x["family"] == fam]
        if not r:
            continue
        succ = [x["time_s"] for x in r if x["outcome"] == "success"]
        out[fam] = {"n": len(r),
                    **{f"{o}_rate": float(np.mean([x["outcome"] == o for x in r])) for o in ("success", "collision", "timeout")},
                    "mean_time_to_goal_s": float(np.mean(succ)) if succ else None,
                    "mean_return": float(np.mean([x["return"] for x in r]))}
    return out


@torch.no_grad()
def openloop_error(agent, episodes, device, context=5, horizon=15, max_range=4.0):
    """Mean absolute LiDAR error (m) at each imagination step, and the same for repeating the last observed scan."""
    wm = agent._wm
    errs, holds = [], []
    for ep in episodes:
        T = len(ep["action"])
        for start in range(0, T - context - horizon, 10):
            sl = slice(start, start + context + horizon)
            n = context + horizon
            data = {"lidar": ep["lidar"][sl], "goal": ep["goal"][sl], "proprio": ep["proprio"][sl],
                    "image": np.zeros((n, 8, 8, 3), np.uint8), "action": ep["action"][sl],
                    "is_first": np.r_[True, np.zeros(n - 1, bool)], "is_terminal": np.zeros(n, bool)}
            data = wm.preprocess({k: v[None] for k, v in data.items()})
            embed = wm.encoder(data)
            # the action stored with step t is the one taken after observing t; Dreamer's observe() pairs each
            # observation with the action taken before it, so shift by one (zero action before the first step)
            prev_act = torch.cat([torch.zeros_like(data["action"][:, :1]), data["action"][:, :-1]], 1)
            post, _ = wm.dynamics.observe(embed[:, :context], prev_act[:, :context], data["is_first"][:, :context])
            init = {k: v[:, -1] for k, v in post.items()}
            prior = wm.dynamics.imagine_with_action(prev_act[:, context:], init)
            pred = wm.heads["decoder"](wm.dynamics.get_feat(prior))["lidar"].mode()[0]
            truth = data["lidar"][0, context:]
            errs.append((pred - truth).abs().mean(-1).cpu().numpy() * max_range)
            holds.append((data["lidar"][0, context - 1][None] - truth).abs().mean(-1).cpu().numpy() * max_range)
    return np.mean(errs, 0), np.mean(holds, 0), len(errs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logdir", required=True)
    p.add_argument("--episodes", type=int, default=100, help="per family")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed0", type=int, default=10_000, help="evaluation scenes use seeds seed0, seed0+1, ...")
    a = p.parse_args()
    out = pathlib.Path(a.out)
    (out / "rollouts").mkdir(parents=True, exist_ok=True)

    agent, _ = load_agent(a.logdir, a.device)
    policies = {"dreamer": DreamerPolicy(agent), "go_to_goal": GoToGoalPolicy(), "random": RandomPolicy(seed=0)}
    results, kept = {}, []
    for name, pol in policies.items():
        rows = []
        for fam in FAMILIES:
            for i in range(a.episodes):
                meta, rec = run_episode(pol, a.seed0 + i, fam)
                rows.append(meta)
                if name == "dreamer":
                    kept.append(rec)
                    if i < 3:
                        np.savez_compressed(out / "rollouts" / f"{fam}_{i}.npz", **rec,
                                            meta=json.dumps(meta))
            print(name, fam, summarize([r for r in rows if r["family"] == fam])[fam], flush=True)
        results[name] = {"summary": summarize(rows), "episodes": rows}

    (out / "eval.json").write_text(json.dumps({k: v["summary"] for k, v in results.items()}, indent=1))
    lines = ["| policy | family | n | success | collision | timeout | mean time to goal (s) |", "|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        for fam, s in r["summary"].items():
            t = f"{s['mean_time_to_goal_s']:.1f}" if s["mean_time_to_goal_s"] is not None else "n/a"
            lines.append(f"| {name} | {fam} | {s['n']} | {s['success_rate']:.2f} | {s['collision_rate']:.2f} | "
                         f"{s['timeout_rate']:.2f} | {t} |")
    (out / "eval.md").write_text("\n".join(lines) + "\n")

    err, hold, n = openloop_error(agent, kept, a.device)
    (out / "openloop.json").write_text(json.dumps({"model_mae_m": err.tolist(), "hold_last_scan_mae_m": hold.tolist(),
                                                   "windows": n, "context_steps": 5}, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    k = np.arange(1, len(err) + 1)
    ax.plot(k, err, marker="o", label="world model, imagined (no observations)")
    ax.plot(k, hold, marker="s", label="repeat last observed scan")
    ax.set_xlabel("imagination step (0.05 s each)")
    ax.set_ylabel("mean LiDAR error (m)")
    ax.set_title(f"Open-loop LiDAR prediction, {n} windows from evaluation episodes")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "openloop.png", dpi=150)
    print((out / "eval.md").read_text())


if __name__ == "__main__":
    main()
