"""Run the Phase 2 simulation episodes: phase2/real_dog_search.py's decision code on the simulated dog (simdog.py).

    ~/Go2X_Tello_Team/.venv/bin/python phase2/sim_batch.py --levels L3,L1,L2,L0 --worker 0 --workers 3

Every (scene, method) pair is one episode: the same scenes (phase2/scenes.py), the same start, limits (240 s of
simulated time, 60 mid-level decisions), detector, motion and safety code for every method. Episodes run in level
order (as given), then scene, then method; a worker takes every workers-th one. Resumable: an episode whose
result file exists is skipped. Needs the render servers (ports 6041 to 6043) and, for the learned method, the model
server (port 6051): phase2/serve_p2.sh.

Scoring from the true final pose (p2world.front_gap: the dog's front point to an object's footprint):
  success         the front is at most 0.65 m from the target chair
  wrong_target    not a success, and the method stopped claiming it had arrived ("stopped at the chair"); the
                  nearest object then is recorded (a distractor chair, the toolbox, or something else)
  search_failure  every other end: time or decision limit, nothing found, chair lost, blocked, approach limit
Output: building_sim/results/phase2/runs/results/<episode>.json and the run folder runs/episodes/<episode>/.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time as real_time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2world as W  # noqa: E402
import real_dog_search as rds  # noqa: E402
import real_dog_vla as rv  # noqa: E402
import simdog  # noqa: E402

ROOT = W.TEAM / "building_sim/results/phase2"
METHODS = ["deterministic", "probabilistic", "learned"]
GAP_OK = 0.65


class Clock(simdog.SimClock):
    perf_counter = staticmethod(real_time.perf_counter)


def score(scene, pose, end_reason):
    objs = scene["objects"]
    gaps = [W.front_gap(pose, o) for o in objs]
    tgt = next(i for i, o in enumerate(objs) if o[4] == "target")
    near = int(np.argmin(gaps))
    if gaps[tgt] <= GAP_OK:
        outcome = "success"
    elif end_reason.startswith("stopped at the chair"):
        outcome = "wrong_target"
    else:
        outcome = "search_failure"
    within = sorted({objs[i][4] if objs[i][0] != "table" or objs[i][4] != "occluder" else "occluder"
                     for i, g in enumerate(gaps) if g <= GAP_OK})
    return {"outcome": outcome, "target_gap_m": round(gaps[tgt], 3), "nearest": objs[near][4] if gaps[near] <= GAP_OK else "none",
            "within_065": within, "nearest_gap_m": round(gaps[near], 3), "gaps": [round(g, 3) for g in gaps]}


def episode(scene, method, pinner, out_root, max_decisions=60, guard=False):
    eid = f"{scene['id']}_{method}"
    out = out_root / "episodes" / eid
    clock = Clock()
    world = simdog.World(scene, clock, render_port=6040 + scene["floor"], seed=scene["seed"])
    rds.time = clock
    rv.time = clock
    argv = ["--method", method, "--dog", "mock", "--instruction", scene["instruction"], "--level", scene["level"],
            "--trial", str(scene["seed"]), "--room-depth", str(scene["room_depth"]), "--room-width", str(scene["room_width"]),
            "--room-door-m", str(scene["room_door_m"]), "--room-lateral-m", str(scene["room_lateral_m"]),
            "--data-dir", str(out_root / "episodes"), "--max-decisions", str(max_decisions)] + ([] if guard else ["--no-fallback-guard"])
    a = rds.prepare(rds.make_parser().parse_args(argv))
    a.quiet = True
    a.dog = "sim"
    for sub in ("inputs",) + (("belief",) if method == "probabilistic" else ()):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "header.json").write_text(json.dumps({"args": vars(a), "instruction": a.instruction, "owl_query": "a " + a.det_phrase,
                                                 "method": method, "level": a.level, "trial": a.trial, "scene": scene}, indent=1))
    lidar = simdog.make_lidar(world, rds.LidarView)
    obj_h = rds.load_sensor()[2]
    det = simdog.SimDetector(world, pinner, a.det_phrase,
                             post=lambda bx, sc, w: rds.gate_boxes(bx, sc, w, a.hfov, obj_h))
    dog = simdog.SimDog(world)
    t_wall = real_time.time()
    err = None
    try:
        end, run = rds.run_episode(a, out, dog, lidar, det, sim=world)
    except SERVER_DOWN:
        raise                                         # a server outage is not an episode result (main exits 75)
    except Exception as e:  # noqa: BLE001
        end, run = f"error: {type(e).__name__}: {e}", None
        err = traceback.format_exc()
    res = {"id": eid, "scene": scene["id"], "method": method, "level": scene["level"], "floor": scene["floor"],
           "room": scene["room"], "seed": scene["seed"], "end_reason": end,
           **score(scene, world.dog.x, end), "t_end_s": round((clock.t_ns - 1_000_000_000_000) / 1e9, 2),
           "decisions": None if run is None else run.decisions, "actions": None if run is None else run.n,
           "frames_detected": det.frames, "contacts": int(world.dog.contacts), "walked_m": round(float(world.dog.dist), 2),
           "final_pose": [round(float(v), 3) for v in world.dog.x], "path": [[round(v, 2) for v in p] for p in world.path],
           "learned": None if run is None or method != "learned" else run.stats,
           "wall_s": round(real_time.time() - t_wall, 1), "error": err}
    if end.startswith("error"):                       # an error is an error even if the dog ended near the target
        res["outcome"] = "error"
    return res


SERVER_DOWN = (ConnectionRefusedError, ConnectionResetError, BrokenPipeError, EOFError)


def servers_up(ports):
    """Every server accepts an authenticated connection (a bare socket would fail the server's handshake)."""
    from multiprocessing.connection import Client
    for p in ports:
        try:
            Client(("127.0.0.1", p), authkey=b"aeb-vla").close()
        except (OSError, EOFError):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="L3,L1,L2,L0")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", default=None, help="comma-separated scene ids")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--scenes", default=str(ROOT / "scenes.json"))
    ap.add_argument("--max-decisions", type=int, default=60, help="secondary analysis only; the study uses 60")
    ap.add_argument("--fallback-guard", action="store_true", help="check of the real-run guard only; not the study")
    ap.add_argument("--stop-at", default=None, help="HH:MM local time: start no episode after this")
    a = ap.parse_args()
    out_root = Path(a.out)
    (out_root / "results").mkdir(parents=True, exist_ok=True)
    scenes = json.loads(Path(a.scenes).read_text())["scenes"]
    seeds = {int(s) for s in a.seeds.split(",")}
    sc_file = ROOT / "start_check.json"                  # rooms without a clear start strip are left out
    skip = set(json.loads(sc_file.read_text())["excluded"]) if sc_file.exists() and Path(a.scenes) == ROOT / "scenes.json" else set()
    jobs = []
    for lv in a.levels.split(","):
        for sc in scenes:
            if sc["level"] != lv or sc["seed"] not in seeds or (a.only and sc["id"] not in a.only.split(",")) \
                    or f"f{sc['floor']}_{sc['room']}" in skip:
                continue
            for m in a.methods.split(","):
                jobs.append((sc, m))
    jobs = jobs[a.worker::a.workers]
    if a.limit:
        jobs = jobs[:a.limit]
    ports = [6041, 6042, 6043] + ([6051] if "learned" in a.methods else [])
    if not servers_up(ports):                         # servers stopped (for example by a MAPLE job): retry later
        print("servers not up; exit 75", flush=True)
        sys.exit(75)
    from perception.pins import OwlPinner
    pinner = OwlPinner()
    done = 0
    for sc, m in jobs:
        f = out_root / "results" / f"{sc['id']}_{m}.json"
        if f.exists():
            continue
        if a.stop_at and real_time.strftime("%H:%M") >= a.stop_at:
            print("stop time reached", flush=True)
            break
        try:
            res = episode(sc, m, pinner, out_root, a.max_decisions, a.fallback_guard)
        except SERVER_DOWN as e:
            print(real_time.strftime("%H:%M:%S"), sc["id"], m, f"server down ({type(e).__name__}); exit 75", flush=True)
            sys.exit(75)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(res))
        tmp.rename(f)
        done += 1
        print(real_time.strftime("%H:%M:%S"), res["id"], res["outcome"], res["end_reason"], "sim %.0f s" % res["t_end_s"],
              "wall %.0f s" % res["wall_s"], "frames", res["frames_detected"], flush=True)
    print("worker done", done, flush=True)


if __name__ == "__main__":
    main()
