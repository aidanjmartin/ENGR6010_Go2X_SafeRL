"""Score one real Phase 2 run against the held-out survey of its layout (phase2/survey.py ground_truth.json).

Both use the dog's LiDAR odometry relative to the pose on the start mark: the survey's start frame and the run's
first pose in record/lidar_odom.jsonl (the run started on the same mark). The run's last pose gives the body front
(0.35 m ahead of the body center); the target gap is the distance from the body front to the target's center minus
the chair's half depth (0.25 m, as the Dec 8 scoring), and success needs at most 0.65 m. The tape measurement on
run_sheet.csv stays the official score; this is the automatic check, with its error sources: the mark placement
(a few cm, a few degrees), the odometry (Measured on hardware on Dec 8: pin and stop agreed within 0.03 to 0.07 m
over 2 to 3 m walks; over long corridor walks the odometry read about 10% short, LOG.md), and the survey's object
centers (spread_m in ground_truth.json).

    python phase2/score_real.py <run folder> --truth <survey folder>/ground_truth.json
Writes <run folder>/score_auto.json and prints it.
"""
import argparse
import json
import math
from pathlib import Path

BODY_FRONT_M, HALF_DEPTH_M, SUCCESS_M = 0.35, 0.25, 0.65


def score(run, truth):
    run = Path(run)
    gt = json.load(open(truth))
    odom = [json.loads(l) for l in open(run / "record" / "lidar_odom.jsonl")]
    if len(odom) < 2:
        raise SystemExit("no LiDAR odometry in the run")
    o0, o1 = odom[0], odom[-1]
    c, s = math.cos(o0["yaw"]), math.sin(o0["yaw"])

    def to_start(x, y):
        dx, dy = x - o0["x"], y - o0["y"]
        return dx * c + dy * s, -dx * s + dy * c
    yaw1 = o1["yaw"] - o0["yaw"]
    bx, by = to_start(o1["x"], o1["y"])
    fx, fy = bx + BODY_FRONT_M * math.cos(yaw1), by + BODY_FRONT_M * math.sin(yaw1)
    objs = []
    for o in gt["objects"]:
        d = math.hypot(o["forward"] - fx, o["left"] - fy)
        objs.append({"label": o["label"], "forward": o["forward"], "left": o["left"],
                     "front_to_center_m": round(d, 2),
                     "is_target": gt["target"] is not None and o["forward"] == gt["target"]["forward"]
                     and o["left"] == gt["target"]["left"] and o["label"] == gt["target"]["label"]})
    objs.sort(key=lambda o: o["front_to_center_m"])
    tgt = next((o for o in objs if o["is_target"]), None)
    summ = json.load(open(run / "summary.json")) if (run / "summary.json").exists() else {}
    gap_lidar = None
    if tgt is not None and (run / "lidar_last.npz").exists():
        # The LiDAR gap at the stop: nearest point of the last map (0.1 to 1.0 m above the floor) to the body front,
        # among points within 0.7 m of where the odometry puts the target (the odometry read walks 10 to 15% short,
        # so it only selects the target's points; the distance itself is the LiDAR's).
        import numpy as np
        z = np.load(run / "lidar_last.npz")
        pts, (px, py, pyaw, pz) = z["pts"], z["pose_xyyawz"]
        floor = pz - 0.40
        pts = pts[(pts[:, 2] > floor + 0.1) & (pts[:, 2] < floor + 1.0)]
        tx = o0["x"] + c * tgt["forward"] - s * tgt["left"]
        ty = o0["y"] + s * tgt["forward"] + c * tgt["left"]
        front = np.array([px + BODY_FRONT_M * math.cos(pyaw), py + BODY_FRONT_M * math.sin(pyaw)])
        sel = np.hypot(pts[:, 0] - tx, pts[:, 1] - ty) < 0.7
        if sel.any():
            gap_lidar = round(float(np.hypot(pts[sel, 0] - front[0], pts[sel, 1] - front[1]).min()), 2)
    gap = None if tgt is None else round(max(tgt["front_to_center_m"] - HALF_DEPTH_M, 0.0), 2)
    res = {"run": run.name, "truth": str(truth), "end_reason": summ.get("end_reason"),
           "final_body": [round(bx, 2), round(by, 2), round(math.degrees(yaw1), 1)],
           "final_front": [round(fx, 2), round(fy, 2)],
           "walked_m": round(sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(odom, odom[1:])), 2),
           "target_gap_odometry_m": gap,
           "target_gap_lidar_m": gap_lidar,
           "success_auto": (gap_lidar if gap_lidar is not None else gap) <= SUCCESS_M if (gap_lidar or gap) is not None else None,
           "final_clearance_m": summ.get("final_clearance_m"),
           "nearest_object": objs[0] if objs else None, "objects_by_distance": objs,
           "note": "automatic check from odometry and the held-out survey; the tape measurement is the official score"}
    (run / "score_auto.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--truth", required=True)
    a = ap.parse_args()
    print(json.dumps(score(a.run, a.truth), indent=1))


if __name__ == "__main__":
    main()
