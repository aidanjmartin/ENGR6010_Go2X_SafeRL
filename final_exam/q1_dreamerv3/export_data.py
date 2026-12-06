"""Copy a sample of DreamerV3's collected training data into the repository, with a data card.

The full replay buffer (train_eps/, one .npz per episode) is several hundred MB, too large for git. This keeps:
  - every random warm-up (prefill) episode: the first --prefill steps the run collected, before any learning, and
  - an evenly spaced sample of the later, policy-collected episodes, up to --max_mb in total,
and writes data/README.md: episode and step counts, outcomes, and what each array holds.

    python final_exam/q1_dreamerv3/export_data.py --logdir runs/dreamer/go2_nav_s0 --out final_exam/q1_dreamerv3/data
"""
import argparse
import json
import pathlib
import shutil

import numpy as np


def outcome(ep):
    if ep["is_terminal"][-1]:
        return "success" if ep["reward"][-1] > 0 else "collision"
    return "timeout"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logdir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prefill", type=int, default=5000)
    p.add_argument("--max_mb", type=float, default=40.0)
    a = p.parse_args()
    files = sorted(pathlib.Path(a.logdir, "train_eps").glob("*.npz"))   # names start with a timestamp: time order
    out = pathlib.Path(a.out)
    (out / "prefill").mkdir(parents=True, exist_ok=True)
    (out / "policy_sample").mkdir(parents=True, exist_ok=True)

    steps, rows, prefill_files = 0, [], []
    for f in files:
        n = int(f.stem.split("-")[-1]) - 1
        with np.load(f) as ep:
            rows.append({"file": f.name, "steps": n, "outcome": outcome(ep), "return": float(ep["reward"].sum())})
        (prefill_files if steps < a.prefill else []).append(f)
        steps += n
    later = [f for f in files if f not in prefill_files]
    for f in prefill_files:
        shutil.copy2(f, out / "prefill" / f.name)
    budget = a.max_mb * 1e6 - sum(f.stat().st_size for f in prefill_files)
    mean_size = np.mean([f.stat().st_size for f in later]) if later else 1
    k = int(min(len(later), max(0, budget // mean_size)))
    picked = [later[i] for i in np.linspace(0, len(later) - 1, k).astype(int)] if k else []
    for f in picked:
        shutil.copy2(f, out / "policy_sample" / f.name)

    def counts(fs):
        names = {f.name for f in fs}
        r = [x for x in rows if x["file"] in names]
        return {"episodes": len(r), "steps": sum(x["steps"] for x in r),
                **{o: sum(x["outcome"] == o for x in r) for o in ("success", "collision", "timeout")}}

    card = {"run": str(a.logdir), "all": counts(files), "prefill": counts(prefill_files), "policy_sample": counts(picked)}
    (out / "summary.json").write_text(json.dumps(card, indent=1))
    (out / "README.md").write_text(f"""# DreamerV3 training data (Go2 X navigation, simulation)

Collected by `train_dreamer.py --configs go2_nav` in run `{pathlib.Path(a.logdir).name}`.

| set | episodes | steps | success | collision | timeout |
|---|---|---|---|---|---|
""" + "\n".join(f"| {k} | {v['episodes']} | {v['steps']} | {v['success']} | {v['collision']} | {v['timeout']} |"
                for k, v in card.items() if k != "run") + """

- `prefill/`: every episode from the random warm-up (uniform random velocity commands), before any learning.
- `policy_sample/`: evenly spaced episodes collected later by the learning agent (closed-loop exploration).
  The full replay buffer stays on basengd; the `all` row counts it.

Each `.npz` is one episode, one row per 0.05 s step (the file name ends in steps + 1):

| array | shape | meaning |
|---|---|---|
| `lidar` | (T, 32) | 2D LiDAR ranges / 4 m, with the training noise and dropouts |
| `goal` | (T, 3) | goal distance / 11.3 m, cos and sin of the body-frame goal bearing |
| `proprio` | (T, 6) | body velocity / limits (0.5 m/s, 0.3 m/s, 0.8 rad/s), previous normalized action |
| `action` | (T, 3) | normalized (vx, vy, wz) command taken at that step, in [-1, 1] |
| `reward` | (T,) | reward received on arriving at that step |
| `is_first`, `is_terminal` | (T,) | episode start; success or collision end |
| `discount` | (T,) | 0 after a terminal step, else 1 |
| `logprob` | (T,) | log-probability of the action under the policy that took it |
| `log_success`, `log_collision` | (T,) | 1 on the step that ended the episode that way (logging only) |
| `image` | (T, 8, 8, 3) | all zeros: a placeholder dreamerv3-torch requires; not used by the model |
""")
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
