"""Track C: convert the collected expert episodes (vla/collect.py .npz files) into a local LeRobotDataset.

    ~/venvs/vla/bin/python vla/convert.py --raw ~/vla_data/raw --out ~/vla_data/lerobot --val-rooms 3

Features: observation.images.camera1 (the Go2 front camera, 240 x 320 RGB), observation.state (one-hot of the
previous mid-level action), action (one-hot of the expert's mid-level action), and the instruction as the task.
A few training rooms are kept out of the dataset as a validation set for checkpoint choice (listed in val.json);
the held-out rooms of results/split.json are never collected.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ACTIONS = ["forward", "left", "right", "stop"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(Path.home() / "vla_data/raw"))
    ap.add_argument("--out", default=str(Path.home() / "vla_data/lerobot"))
    ap.add_argument("--val-rooms", type=int, default=3)
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    raw = Path(a.raw)
    eps = list({e["name"]: e for e in (json.loads(l) for f in sorted(raw.glob("episodes_*.jsonl")) for l in open(f))}.values())
    rooms = sorted({(e["floor"], e["room"]) for e in eps})
    rs = np.random.default_rng(0)
    val = {tuple(r) for r in np.array(rooms, dtype=object)[rs.choice(len(rooms), a.val_rooms, replace=False)]}
    feats = {
        "observation.images.camera1": {"dtype": "image", "shape": (240, 320, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (4,), "names": [f"prev_{x}" for x in ACTIONS]},
        "action": {"dtype": "float32", "shape": (4,), "names": ACTIONS},
    }
    ds = LeRobotDataset.create(repo_id="local/aeb_vla", fps=2, features=feats, root=a.out, robot_type="go2x",
                               use_videos=False, image_writer_threads=8)
    n_fr = n_ep = 0
    for e in eps:
        if (e["floor"], e["room"]) in val or not e["success"]:
            continue                                   # train only on successful expert episodes
        z = np.load(raw / f"{e['name']}.npz")
        I = np.eye(4, dtype=np.float32)
        for t in range(len(z["action"])):
            ds.add_frame({"observation.images.camera1": z["images"][t], "observation.state": I[int(z["prev_action"][t])],
                          "action": I[int(z["action"][t])], "task": e["instruction"]})
            n_fr += 1
        ds.save_episode()
        n_ep += 1
    ds.finalize()
    info = {"episodes": n_ep, "frames": n_fr, "val_rooms": sorted(f"{f}:{r}" for f, r in val),
            "train_rooms": sorted(f"{f}:{r}" for f, r in rooms if (f, r) not in val),
            "expert_success_all": float(np.mean([e["success"] for e in eps])), "collected_episodes": len(eps)}
    (Path(a.out).parent / "dataset_info.json").write_text(json.dumps(info, indent=1))
    print(info)


if __name__ == "__main__":
    main()
