"""Convert real Go2 X walks into DreamerV3 replay episodes, in the same format as the simulated ones.

Source: the Stage 3 walks of the Go2X_Tello_Team project (AEB first floor, December 2026), recorded by hw/mission.py
over the dog's WebRTC hotspot link. Each walk folder set, keyed by its start stamp <s>, holds:
  <s>_mission_dog_webrtc/commands.jsonl   every velocity command sent (after the safety limits), 20 Hz
  <s>_mission_dog_webrtc/state.jsonl      sport-mode state: odometry position, IMU yaw, velocity, 20 Hz
  <s>_maps/map_<t>.npz                    the dog's own L1 LiDAR point cloud around it (about 3.2 m) in the odometry
                                          frame, about once a second
The navigation stack (A* route, LQR tracker, LiDAR obstacle monitor) drove these walks, with the handheld remote
for takeovers; they are real trajectories, not hand teleoperation.

Per command step (0.05 s), using the latest state and LiDAR map at or before it:
  lidar    32 beams over 360 degrees in the body frame, beam 0 straight ahead: for each 11.25 degree sector, the
           nearest LiDAR point 0.2 to 1.6 m above the floor and more than 0.5 m from the body center; no point ->
           4 m. Divided by 4 m. The floor is odometry z minus 0.40 m, and 0.2 m clears the floor layer; 0.5 m clears
           the dog itself (both as in the robot team's hw/go2_lidar.py). 0.2 to 1.6 m joins that code's obstacle
           band (0.2 to 0.8 m) and wall band (0.5 to 1.6 m).
           The real sensor sees about 3.2 m, so anything from 3.2 to 4 m reads as max range on the robot.
  goal     hindsight goal: the dog's own position 3 m further along the path it actually walked (or the end of
           the walk). Encoded as in simulation: distance / 11.31 m, cos and sin of the body-frame bearing.
  proprio  measured body velocity (the sport-mode state's velocity, already in the body frame: it correlates 0.79
           with the forward command, against -0.28 once rotated by yaw) and yaw rate / (0.5, 0.3, 0.8), clipped to
           [-1, 1], and the previous action.
  action   the command sent / (0.5, 0.3, 0.8), clipped to [-1, 1]. The robot team ran up to 1.0 m/s and 2.0 rad/s,
           above the simulation's limits, so fast commands saturate; summary.json counts how often.
  reward   the simulation's progress reward toward that step's goal, 2 per metre, minus 0.005 per step.
Episodes are cut where the dog stands still for more than 2 s (zero command and under 0.05 m/s) and at 800 steps;
pieces under 64 steps are dropped. No episode ends in success or collision (is_terminal is always false).

    python final_exam/q1_dreamerv3/real_walks_to_replay.py --data-dir ~/robot-team-data/stage3 --out runs/dreamer/real_eps
"""
import argparse
import bisect
import glob
import json
import os
import pathlib

import numpy as np

LIMITS = np.array([0.5, 0.3, 0.8])
N_BEAMS, MAX_RANGE, DIST_SCALE = 32, 4.0, float(np.hypot(8.0, 8.0))
BAND = (0.2, 1.6)
SELF_RADIUS = 0.5
BODY_HEIGHT_M = 0.40   # odometry z minus floor z (Go2X_Tello_Team hw/go2_lidar.py, from the step 6 recordings)
GOAL_AHEAD_M = 3.0
DT = 0.05


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_walk(data_dir, stamp):
    run = data_dir / f"{stamp}_mission_dog_webrtc"
    cmds = read_jsonl(run / "commands.jsonl")
    states = [s for s in read_jsonl(run / "state.jsonl") if s.get("topic") == "rt/lf/sportmodestate"]
    maps = sorted(glob.glob(str(data_dir / f"{stamp}_maps" / "map_*.npz")), key=lambda f: int(f.rsplit("_", 1)[1][:-4]))
    return cmds, states, maps


def scan(points, x, y, yaw, floor_z):
    rel = points[:, :2] - (x, y)
    z = points[:, 2] - floor_z
    keep = (z > BAND[0]) & (z < BAND[1])
    rel = rel[keep]
    r = np.hypot(rel[:, 0], rel[:, 1])
    keep = (r > SELF_RADIUS) & (r < MAX_RANGE)
    rel, r = rel[keep], r[keep]
    ang = (np.arctan2(rel[:, 1], rel[:, 0]) - yaw) % (2 * np.pi)
    beam = np.rint(ang / (2 * np.pi / N_BEAMS)).astype(int) % N_BEAMS
    out = np.full(N_BEAMS, MAX_RANGE)
    np.minimum.at(out, beam, r)
    return out


def convert_walk(data_dir, stamp):
    cmds, states, map_files = load_walk(data_dir, stamp)
    if len(cmds) < 64 or not states or not map_files:
        return [], {}
    st_t = np.array([s["t_mono_ns"] for s in states])
    st_xy = np.array([s["data"]["position"][:2] for s in states])
    st_yaw = np.array([s["data"]["imu_state"]["rpy"][2] for s in states])
    st_v = np.array([s["data"]["velocity"][:2] + [s["data"]["yaw_speed"]] for s in states])
    map_t = [int(f.rsplit("_", 1)[1][:-4]) for f in map_files]
    cache = {}

    def map_at(t):
        i = bisect.bisect_right(map_t, t) - 1
        if i < 0:
            return None
        if i not in cache:
            z = np.load(map_files[i])
            cache.clear()
            cache[i] = (z["points"].astype(np.float64), float(z["odom"][3]) - BODY_HEIGHT_M)
        return cache[i]

    rows = []
    for c in cmds:
        t = c["t_mono_ns"]
        j = np.searchsorted(st_t, t, side="right") - 1
        m = map_at(t)
        if j < 0 or m is None:
            continue
        x, y = st_xy[j]
        yaw = st_yaw[j]
        v_body = st_v[j]
        rows.append({"t": t, "x": x, "y": y, "yaw": yaw, "v": v_body, "sent": np.array(c["sent"], float),
                     "ranges": scan(m[0], x, y, yaw, m[1])})
    if len(rows) < 64:
        return [], {}

    # cut where the dog stands still for more than 2 s
    still = np.array([np.allclose(r["sent"], 0) and np.hypot(*r["v"][:2]) < 0.05 for r in rows])
    pieces, start, run = [], 0, 0
    for i, s in enumerate(still):
        run = run + 1 if s else 0
        if run == 40:
            pieces.append((start, i - 39))
        if run >= 40:
            start = i + 1
    pieces.append((start, len(rows)))
    pieces = [(a + k, min(a + k + 800, b)) for a, b in pieces for k in range(0, max(b - a, 0), 800)]
    pieces = [(a, b) for a, b in pieces if b - a >= 64]

    sent_all = np.array([r["sent"] for r in rows])
    stats = {"steps_read": len(rows), "saturated_fraction": (np.abs(sent_all) > LIMITS + 1e-9).mean(0).round(3).tolist()}
    episodes = []
    for a, b in pieces:
        seg = rows[a:b]
        xy = np.array([[r["x"], r["y"]] for r in seg])
        arc = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        goal_idx = np.minimum(np.searchsorted(arc, arc + GOAL_AHEAD_M), len(seg) - 1)
        T = len(seg)
        ep = {k: [] for k in ("lidar", "goal", "proprio", "action", "reward")}
        prev_action = np.zeros(3)
        for i, r in enumerate(seg):
            g = xy[goal_idx[i]]
            d = np.hypot(*(g - xy[i]))
            bearing = (np.arctan2(g[1] - xy[i][1], g[0] - xy[i][0]) - r["yaw"] + np.pi) % (2 * np.pi) - np.pi
            action = np.clip(r["sent"] / LIMITS, -1, 1)
            ep["lidar"].append(r["ranges"] / MAX_RANGE)
            ep["goal"].append([min(d / DIST_SCALE, 1.0), np.cos(bearing), np.sin(bearing)])
            ep["proprio"].append(np.r_[np.clip(r["v"] / LIMITS, -1, 1), prev_action])
            ep["action"].append(action)
            # progress toward this step's goal over the next step (the reward Dreamer sees on arriving at i + 1)
            if i + 1 < T:
                ep["reward"].append(2.0 * (d - np.hypot(*(g - xy[i + 1]))) - 0.005)
            prev_action = action
        # dreamerv3-torch stores the reward received on arriving at a step and the action taken from it; the first
        # step has reward 0, and the last step's action is never trained on
        reward = np.r_[0.0, ep["reward"]]
        out = {"lidar": np.array(ep["lidar"], np.float32), "goal": np.array(ep["goal"], np.float32),
               "proprio": np.array(ep["proprio"], np.float32), "action": np.array(ep["action"], np.float32),
               "reward": reward.astype(np.float32), "is_first": np.r_[True, np.zeros(T - 1, bool)],
               "is_terminal": np.zeros(T, bool), "discount": np.ones(T, np.float32),
               "logprob": np.zeros(T, np.float32), "image": np.zeros((T, 8, 8, 3), np.uint8),
               "log_success": np.zeros(T, np.float32), "log_collision": np.zeros(T, np.float32),
               "pose": np.array([[r["x"], r["y"], r["yaw"]] for r in seg], np.float32),
               "t_mono_ns": np.array([r["t"] for r in seg], np.int64)}
        episodes.append(out)
    stats["episodes"] = len(episodes)
    stats["episode_steps"] = [len(e["action"]) for e in episodes]
    return episodes, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    data_dir = pathlib.Path(os.path.expanduser(a.data_dir))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stamps = sorted(os.path.basename(d)[: -len("_mission_dog_webrtc")] for d in glob.glob(str(data_dir / "*_mission_dog_webrtc")))
    summary = {}
    for s in stamps:
        eps, stats = convert_walk(data_dir, s)
        for k, ep in enumerate(eps):
            T = len(ep["action"])
            np.savez_compressed(out / f"real{s}-{k:02d}-{T + 1}.npz", **ep)
        if eps:
            summary[s] = stats
            print(s, stats, flush=True)
    total = sum(sum(v["episode_steps"]) for v in summary.values())
    summary["_total"] = {"walks": len(summary), "episodes": sum(v["episodes"] for v in summary.values()),
                         "steps": total, "minutes": round(total * DT / 60, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(summary["_total"])


if __name__ == "__main__":
    main()
