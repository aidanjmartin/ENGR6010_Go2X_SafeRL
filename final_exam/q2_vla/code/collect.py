"""Track C data: run the expert on TRAINING rooms and record the dog's Gazebo front-camera image, the instruction,
the previous action and the expert's mid-level action at every step.

    source /opt/ros/jazzy/setup.bash
    python3 vla/collect.py --floor 1 --shard 0 --shards 2 --episodes 12 --out ~/vla_data/raw

One .npz per episode (images T x H x W x 3, action, prev_action) and one line in episodes.jsonl.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bsim.maps import ROOT  # noqa: E402
from vla.gzcam import GzCam  # noqa: E402
from vla.task import ACTIONS, INSTRUCTION, RoomTask  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", type=int, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed0", type=int, default=50000)
    ap.add_argument("--out", default=str(Path.home() / "vla_data/raw"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sp = json.loads((ROOT / "results" / "split.json").read_text())
    rooms = sorted(r["room"] for r in sp[a.split] if r["floor"] == a.floor)
    jobs = [(rm, a.seed0 + 1000 * a.floor + 37 * i + k) for i, rm in enumerate(rooms) for k in range(a.episodes)]
    jobs = jobs[a.shard::a.shards]
    cam = GzCam(a.floor)
    log = open(out / f"episodes_f{a.floor}_s{a.shard}.jsonl", "a")
    done = {l.split('"name": "')[1].split('"')[0] for l in open(out / f"episodes_f{a.floor}_s{a.shard}.jsonl")} \
        if (out / f"episodes_f{a.floor}_s{a.shard}.jsonl").exists() else set()
    t0 = time.time()
    for rm, seed in jobs:
        name = f"f{a.floor}_{rm}_{seed}"
        if name in done:
            continue
        try:
            task = RoomTask(a.floor, rm, seed)
        except Exception as e:  # noqa: BLE001
            print("skip", name, repr(e), flush=True)
            continue
        cam.set_chairs(task.m.world.chairs[a.floor])
        imgs, acts, prevs, poses = [], [], [], []
        while not task.done:
            x = task.m.dog.x
            imgs.append(cam.render(x[0], x[1], x[2]))
            act = task.expert()
            acts.append(act)
            prevs.append(task.prev)
            poses.append(x.copy())
            task.execute(act)
        np.savez_compressed(out / f"{name}.npz", images=np.array(imgs, np.uint8), action=np.array(acts, np.int8),
                            prev_action=np.array(prevs, np.int8), pose=np.array(poses, np.float32))
        rec = {"name": name, "floor": a.floor, "room": rm, "seed": seed, "steps": len(acts), "success": task.success(),
               "gap_m": round(task.gap(), 2), "sim_s": round(task.m.t - task.t0, 1),
               "actions": {k: int(sum(1 for x in acts if x == i)) for i, k in enumerate(ACTIONS)},
               "instruction": INSTRUCTION}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, round(time.time() - t0), "s", flush=True)
    cam.close()


if __name__ == "__main__":
    main()
