"""Digital-twin replay of one real Question 2 run: the dog's front camera beside its 2D twin, from the run's logs.

    python final_exam/q2_vla/twin_replay.py ~/robot-team-data/vla_room/<run folder>     # writes twin_video.mp4

Left: the camera frame (record/camera.mp4, placed by its arrival time from camera_frames.jsonl) with the latest
decision. Right: the twin, top down, in the dog's odometry frame turned so the start heading points up:
  - the dog: its 0.70 x 0.31 m footprint (building_sim/config.yaml, Unitree Go2 spec) at the pose the run used
    (dog state log, position and IMU yaw, the same pose as decisions.jsonl pose_odom), its trail, and the 0.6 m
    wide strip ahead the walking rule checks, drawn to the LiDAR clearance;
  - the LiDAR map nearest in time before the frame (maps/*.npz from twin_record.py; lidar_last.npz in runs from
    before it), placed by its own pose relative to the dog: red, the obstacle band the run used (0.2 to 0.8 m
    above the floor estimate, real_dog_vla.py); gray, other points up to 1.6 m;
  - the target: for the search runs, the chair estimate from the box bearing and the LiDAR gap; for the
    probabilistic run, the belief map (belief/*.npy, darker = more probable) and the pin; for SmolVLA, the action.
Every number drawn comes from the run's files; nothing is simulated.
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))      # Phase 2: video_writer.py is copied next to this file
from video_writer import H264Writer  # noqa: E402

DOG_L, DOG_W = 0.70, 0.31
BODY_FRONT, HALF_STRIP = 0.35, 0.30
BODY_HEIGHT, BAND = 0.40, (0.2, 0.8)
CW, CH, TW = 720, 540, 540           # camera panel, height, twin panel
ACTIONS = ["forward", "left", "right", "stop"]


def text(img, s, org, scale=0.55, color=(255, 255, 255), th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def load_states(run):
    """(t_ns, x, y, yaw) from the dog log's state.jsonl (sport-mode position and IMU yaw)."""
    files = sorted(glob.glob(str(run / "*_webrtc" / "state.jsonl"))) + sorted(glob.glob(str(run / "*_shadow" / "state.jsonl")))
    rows = []
    for f in files:
        for line in open(f):
            r = json.loads(line)
            d = r.get("data", {})
            try:
                rows.append((r["t_mono_ns"], d["position"][0], d["position"][1], d["imu_state"]["rpy"][2]))
            except (KeyError, TypeError, IndexError):
                pass
    return np.array(rows, float) if rows else None


def load_maps(run):
    maps = []
    for f in sorted(glob.glob(str(run / "maps" / "map_*.npz"))):
        maps.append((int(Path(f).stem.split("_")[1]), f))
    if not maps and (run / "lidar_last.npz").exists():
        maps.append((None, str(run / "lidar_last.npz")))
    return maps


def map_in_body(f):
    """LiDAR map points in the body frame of the pose the map came with: (bx, by, height above the floor estimate)."""
    z = np.load(f)
    p = z["points"] if "points" in z else z["pts"]
    o = z["odom"] if "odom" in z else z["pose_xyyawz"]
    x, y, yaw, zb = [float(v) for v in o[:4]]
    dx, dy = p[:, 0] - x, p[:, 1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack([c * dx + s * dy, -s * dx + c * dy, p[:, 2] - (zb - BODY_HEIGHT)])


def interp_pose(S, t):
    if S is None:
        return None
    i = int(np.searchsorted(S[:, 0], t))
    i = min(max(i, 1), len(S) - 1)
    a, b = S[i - 1], S[i]
    w = 0.0 if b[0] == a[0] else min(max((t - a[0]) / (b[0] - a[0]), 0.0), 1.0)
    yaw = a[3] + w * math.atan2(math.sin(b[3] - a[3]), math.cos(b[3] - a[3]))
    return np.array([a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2]), yaw])


class View:
    """Odometry frame -> twin pixels, start heading up."""

    def __init__(self, origin, yaw0, center, span):
        self.o, self.c, self.s = np.asarray(origin, float), math.cos(yaw0), math.sin(yaw0)
        self.center = np.asarray(center, float)
        self.k = (TW - 40) / span

    def start_frame(self, xy):
        d = np.asarray(xy, float) - self.o
        return np.stack([self.c * d[..., 0] + self.s * d[..., 1], -self.s * d[..., 0] + self.c * d[..., 1]], -1)

    def px(self, xy):
        u = self.start_frame(xy) - self.center
        return np.stack([TW / 2 - u[..., 1] * self.k, TW / 2 - u[..., 0] * self.k], -1)


def body_to_odom(pose, b):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    b = np.asarray(b, float)
    return np.stack([x + c * b[..., 0] - s * b[..., 1], y + s * b[..., 0] + c * b[..., 1]], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = Path(a.run).expanduser()
    header = json.loads((run / "header.json").read_text())
    hfov = header["args"].get("hfov") or header["args"].get("real_hfov")
    dec = [json.loads(line) for line in open(run / "decisions.jsonl")]
    summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    frames = [json.loads(line) for line in open(run / "record" / "camera_frames.jsonl")]
    times = np.array([f["t_mono_ns"] for f in frames])
    S = load_states(run)
    if S is None or len(S) < 2:                       # fall back to the decision poses
        S = np.array([[d["t_mono_ns"], *d["pose_odom"][:3]] for d in dec], float)
    maps = load_maps(run)
    map_t = np.array([m[0] if m[0] is not None else 0 for m in maps])
    cells = np.load(run / "belief" / "cells.npy") if (run / "belief" / "cells.npy").exists() else None
    dec_t = np.array([d["t_mono_ns"] for d in dec]) if dec else np.zeros(0)

    p0 = S[0, 1:]
    inside = (S[:, 0] >= times[0]) & (S[:, 0] <= times[-1])
    trail_all = S[inside, 1:3] if inside.any() else S[:, 1:3]
    tmp = View(p0[:2], p0[2], (0, 0), 1.0)
    pts = tmp.start_frame(trail_all)
    lo, hi = pts.min(0) - 2.0, pts.max(0) + 2.0
    lo[0], hi[0] = min(lo[0], -1.0), max(hi[0], 4.0)
    span = float(max(hi - lo).max())
    view = View(p0[:2], p0[2], (lo + hi) / 2, span)

    fps = (len(times) - 1) / max((times[-1] - times[0]) / 1e9, 1e-3) if len(times) > 1 else 14.0
    out = Path(a.out) if a.out else run / "twin_video.mp4"
    vw = H264Writer(str(out), fps, (CW + TW, CH), crf=20)
    cap = cv2.VideoCapture(str(run / "record" / "camera.mp4"))
    cache = {}
    trail = []
    chair_est = None
    last = None
    k = -1
    for k, t in enumerate(times):
        ok, frame = cap.read()
        if not ok:
            break
        img = np.full((CH, CW + TW, 3), 25, np.uint8)
        cam = cv2.resize(frame, (CW, CW * frame.shape[0] // frame.shape[1]), interpolation=cv2.INTER_AREA)
        img[:cam.shape[0], :CW] = cam
        j = int(np.searchsorted(dec_t, t, side="right")) - 1
        d = dec[j] if j >= 0 else None
        y0 = cam.shape[0] + 24
        if d is None:
            text(img, "standing up", (12, y0), 0.7)
        else:
            text(img, f"step {d['step'] + 1}: {d['action']}" + (f"  ({d['phase']})" if "phase" in d else ""), (12, y0), 0.7)
            if "scores" in d:
                text(img, "scores  " + "   ".join(f"{n[0]} {v:+.2f}" for n, v in zip(ACTIONS, d["scores"])), (12, y0 + 28))
            elif "note" in d:
                text(img, d["note"], (12, y0 + 28))
            r = d.get("result")
            if r:
                text(img, str(r)[:70], (12, y0 + 54))
            if d.get("box") and hfov:
                s = cam.shape[1] / frame.shape[1]
                b = [int(v * s) for v in d["box"]]
                if j >= 0 and abs(t - d.get("frame_t_mono_ns", t)) < 1.5e9:
                    cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (60, 60, 255), 2)
        text(img, header.get("instruction", "")[:95], (12, CH - 12), 0.45, (200, 200, 200))

        # ---- twin
        tw = np.full((CH, TW, 3), 235, np.uint8)
        for g in np.arange(math.floor(lo.min()) - 5, math.ceil(hi.max()) + 6):
            for a0, a1 in (((g, -50), (g, 50)), ((-50, g), (50, g))):
                q = view.px(np.array([[*a0], [*a1]]) @ np.array([[view.c, view.s], [-view.s, view.c]]) + view.o)
                cv2.line(tw, tuple(q[0].astype(int)), tuple(q[1].astype(int)), (220, 220, 220), 1)
        pose = interp_pose(S, t)
        mi = int(np.searchsorted(map_t, t, side="right")) - 1 if maps and maps[0][0] is not None else 0
        if maps and mi >= 0:
            f = maps[mi][1]
            if f not in cache:
                cache.clear()
                cache[f] = map_in_body(f)
            mb = cache[f]
            mpose = interp_pose(S, maps[mi][0]) if maps[mi][0] is not None else pose
            keep = (mb[:, 2] > 0.05) & (mb[:, 2] < 1.6)
            band = (mb[:, 2] > BAND[0]) & (mb[:, 2] < BAND[1])
            for sel, col in ((keep & ~band, (170, 170, 170)), (keep & band, (40, 40, 220))):
                q = view.px(body_to_odom(mpose, mb[sel, :2])).astype(int)
                q = q[(q[:, 0] >= 0) & (q[:, 0] < TW - 1) & (q[:, 1] >= 0) & (q[:, 1] < CH - 1)]
                for du in (0, 1):
                    for dv in (0, 1):
                        tw[q[:, 1] + dv, q[:, 0] + du] = col
        if cells is not None and d is not None:
            bf = run / "belief" / f"step_{d['step']:03d}.npy"
            if bf.exists():
                b = np.load(bf)
                q = view.px(cells).astype(int)
                v = b / max(b.max(), 1e-12)
                for (u_, w_), vv in zip(q, v):
                    if 0 <= u_ < TW and 0 <= w_ < CH and vv > 0.02:
                        c = int(235 - 200 * vv)
                        cv2.circle(tw, (u_, w_), 2, (c, 235, c) if vv < 0.5 else (0, int(160 * (1 - vv)) + 60, 0), -1)
            if d.get("pin_xy") or d.get("belief_best_xy"):
                pq = view.px(np.array(d.get("pin_xy") or d["belief_best_xy"])).astype(int)
                cv2.drawMarker(tw, tuple(pq), (0, 120, 0), cv2.MARKER_CROSS, 16, 2)
        if pose is not None:
            trail.append(pose[:2])
            if len(trail) > 1:
                cv2.polylines(tw, [view.px(np.array(trail)).astype(np.int32)], False, (200, 120, 40), 2)
            if d is not None and d.get("clearance_m") is not None:
                c = min(float(d["clearance_m"]) if np.isfinite(d["clearance_m"]) else 3.0, 3.0)
                strip = body_to_odom(pose, [[BODY_FRONT, HALF_STRIP], [BODY_FRONT + c, HALF_STRIP],
                                            [BODY_FRONT + c, -HALF_STRIP], [BODY_FRONT, -HALF_STRIP]])
                cv2.polylines(tw, [view.px(strip).astype(np.int32)], True, (60, 170, 60), 1)
            if d is not None and d.get("box") and d.get("chair_gap_m") is not None and hfov \
                    and np.isfinite(d["chair_gap_m"]):
                w_img = frames[0]["w"]
                f_px = (w_img / 2) / math.tan(math.radians(hfov) / 2)
                bx = d["box"]
                brg = -math.atan((0.5 * (bx[0] + bx[2]) - w_img / 2) / f_px)
                r = d["chair_gap_m"] + BODY_FRONT + 0.25
                dp = d["pose_odom"]
                chair_est = body_to_odom(dp, [r * math.cos(brg), r * math.sin(brg)])
            if chair_est is not None:
                cq = view.px(chair_est).astype(int)
                cv2.circle(tw, tuple(cq), max(3, int(0.3 * view.k)), (200, 90, 30), 2)
                text(tw, "chair (box bearing + LiDAR)", (cq[0] + 10, cq[1] - 8), 0.4, (200, 90, 30))
            body = body_to_odom(pose, [[DOG_L / 2, DOG_W / 2], [DOG_L / 2, -DOG_W / 2], [-DOG_L / 2, -DOG_W / 2],
                                       [-DOG_L / 2, DOG_W / 2]])
            cv2.fillPoly(tw, [view.px(body).astype(np.int32)], (60, 60, 60))
            nose = view.px(body_to_odom(pose, [[DOG_L / 2, 0], [DOG_L / 2 + 0.15, 0]])).astype(int)
            cv2.arrowedLine(tw, tuple(nose[0]), tuple(nose[1]), (0, 200, 255), 2, tipLength=0.5)
        cv2.rectangle(tw, (0, 0), (TW - 1, CH - 1), (120, 120, 120), 1)
        text(tw, "digital twin (odometry frame, 1 m grid)", (10, 20), 0.5, (40, 40, 40))
        text(tw, "red: LiDAR obstacle band   gray: other LiDAR   green: walking strip", (10, CH - 12), 0.4, (60, 60, 60))
        if d is not None:
            c = d.get("clearance_m")
            text(tw, f"t {d['t_s']:.1f} s   clearance {c:.2f} m" if c is not None and np.isfinite(c) else f"t {d['t_s']:.1f} s",
                 (10, 42), 0.5, (40, 40, 40))
        img[:, CW:] = tw
        vw.write(img)
        last = img
    if last is not None and summary:
        end = last.copy()
        end[CH // 2 - 30:CH // 2 + 12, :] = (25, 25, 25)
        text(end, f"END: {summary['end_reason'][:60]}, {summary['actions']} steps, {summary['duration_s']} s",
             (16, CH // 2), 0.8, (80, 255, 80), 2)
        for _ in range(int(fps * 3)):
            vw.write(end)
    vw.release()
    print(f"wrote {out}: {k + 1} frames at {fps:.1f} frames/s, {len(dec)} decisions, {len(maps)} LiDAR maps")


if __name__ == "__main__":
    main()
