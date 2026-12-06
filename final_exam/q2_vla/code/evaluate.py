"""Track C closed-loop evaluation on HELD-OUT rooms: the room task of vla/task.py from the same door and chairs.

    source /opt/ros/jazzy/setup.bash
    python3 vla/evaluate.py --floor 3 --methods vla,expert,search --seeds 3 --out ~/vla_data/eval

Methods
  vla     the fine-tuned SmolVLA (vla/policy_server.py on port 6011) reads the Gazebo front-camera image, the
          instruction and the previous action, and picks the next mid-level action; bsim executes it.
  expert  the privileged expert that made the training data (knows the chair position and when it is in view).
  search  the batch simulation's deterministic room search (dog_alone: scan points, full turns, the measured OWLv2
          detection model, a pin after two detections, the lidar final approach) from the same door; no images.
Writes one JSON line per episode.
"""
import argparse
import json
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bsim.maps import ROOT  # noqa: E402
from bsim.mission import MissionFail  # noqa: E402
from vla.task import INSTRUCTION, RoomTask  # noqa: E402


def run_search(task):
    m = task.m
    door = m.room["doors"][0]
    try:
        m._dog_search(m.room, door)
        if m.pin is not None:
            m.dog_goto(m.pin, stop_dist=0.75, clear_near=m.pin)
            m._final_approach()
    except MissionFail:
        pass
    return {"pinned": m.pin is not None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", type=int, required=True)
    ap.add_argument("--methods", default="vla,expert,search")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=90000)
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--port", type=int, default=6011)
    ap.add_argument("--tag", default="")
    ap.add_argument("--rooms", default=None, help="comma list of room ids on this floor (overrides --split)")
    ap.add_argument("--out", default=str(Path.home() / "vla_data/eval"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sp = json.loads((ROOT / "results" / "split.json").read_text())
    rooms = sorted(r["room"] for r in sp[a.split] if r["floor"] == a.floor) if not a.rooms else a.rooms.split(",")
    methods = a.methods.split(",")
    cam = None
    if "vla" in methods:
        from vla.gzcam import GzCam
        cam = GzCam(a.floor)
        conn = Client(("127.0.0.1", a.port), authkey=b"aeb-vla")
    fn = out / f"eval{a.tag}_f{a.floor}.jsonl"
    done = {(r["method"], r["room"], r["seed"]) for r in map(json.loads, open(fn))} if fn.exists() else set()
    fh = open(fn, "a")
    for i, rm in enumerate(rooms):
        for k in range(a.seeds):
            seed = a.seed0 + 1000 * a.floor + 37 * i + k
            for meth in methods:
                if (meth, rm, seed) in done:
                    continue
                t0 = time.time()
                try:
                    task = RoomTask(a.floor, rm, seed)
                except Exception as e:  # noqa: BLE001
                    print("skip", rm, seed, repr(e), flush=True)
                    continue
                extra = {}
                acts = []
                if meth == "search":
                    extra = run_search(task)
                else:
                    if cam is not None:
                        cam.set_chairs(task.m.world.chairs[a.floor])
                    while not task.done:
                        if meth == "expert":
                            act = task.expert()
                        else:
                            x = task.m.dog.x
                            img = cam.render(x[0], x[1], x[2])
                            st = [0.0] * 4
                            st[task.prev] = 1.0
                            conn.send({"image": img.tobytes(), "h": img.shape[0], "w": img.shape[1], "state": st,
                                       "task": INSTRUCTION})
                            act = conn.recv()["action"]
                        acts.append(act)
                        try:
                            task.execute(act)
                        except MissionFail:
                            break
                rec = {"method": meth, "floor": a.floor, "room": rm, "seed": seed, "success": task.success(),
                       "gap_m": round(task.gap(), 2), "sim_s": round(task.m.t - task.t0, 1), "steps": len(acts),
                       "stopped": bool(acts and acts[-1] == 3), "dog_contacts": task.m.dog.contacts,
                       "wall_s": round(time.time() - t0, 1), **extra}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(rec, flush=True)
    if cam is not None:
        cam.close()


if __name__ == "__main__":
    main()
