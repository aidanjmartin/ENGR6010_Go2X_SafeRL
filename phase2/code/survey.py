"""Ground-truth survey of a Phase 2 layout with the dog's own sensors, read only (no stand, no Move, no StopMove).

The search methods never read this file's output: it is held out and used only to score runs (phase2/score_real.py).

Procedure (Aidan): stand the dog on the start mark, facing the search area; start this script; keep the dog still
for the first --still-s seconds (that pose is the start frame); then walk the dog around the search area with the
handheld remote so the camera sees every prop from within about 3 m; the script stops after --seconds (or Ctrl-C).

What it records, from the same link the runs use (WebRTC over the hotspot): the LiDAR odometry pose
(rt/utlidar/robot_pose, the stream the runs' record/lidar_odom.jsonl holds), the LiDAR voxel maps and the front
camera. A worker runs OWLv2 (the runs' detector) on the newest frame with the queries --queries; each box gets a
bearing from its column (74.9 degree view) and a range from the newest LiDAR map along that bearing (camera 0.30 m
ahead of the body center), or from the box height for chairs (0.85 m) and tables (0.75 m) when the LiDAR has
nothing there. Positions go to the start frame (forward along the start heading, left positive, origin at the body
center). Afterwards detections of one label within 0.6 m are merged; a cluster needs --min-hits detections.

Output in <data-dir>/<UTC>_survey_<level>/: ground_truth.json (objects with forward, left, hits, best score; the
target guess: L0/L1 the chair cluster with the most hits, L2/L3 the chair cluster nearest the toolbox), survey.png
(LiDAR map plus objects), detections.jsonl, frames/ (every 3 s), record/camera.mp4, maps.npz.

    cd ~/Go2X_Tello_Team && source .venv/bin/activate
    python phase2/survey.py --hardware --level L1 --seconds 120
    python phase2/survey.py --replay <survey folder>          # recompute clusters and picture, no dog
"""
import argparse
import json
import math
import signal
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_dog_vla as rv  # noqa: E402  (puts the team repo on sys.path)

CAM_AHEAD_M = 0.30
HEIGHTS = {"chair": 0.85, "table": 0.75}
QUERIES = "a blue chair;a red toolbox;a trash can;a table"
CHECKLIST = [
    "Read only: this script connects, subscribes and asks the motion-switcher query; it sends no stand, Move, "
    "StopMove or Damp. You walk the dog with the handheld remote.",
    "The dog stands on the start mark facing the search area; keep it still for the first seconds.",
    "Keep people out of the camera view where you can (people are not props).",
]


def label_noun(q):
    return q.split()[-1]


def to_start(xy, start):
    x0, y0, yaw0 = start
    d = np.asarray(xy, float) - [x0, y0]
    c, s = math.cos(yaw0), math.sin(yaw0)
    return np.stack([d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c], -1)


def cluster(dets, radius=0.6, min_hits=3):
    """Greedy merge per label, strongest first; position = median of members."""
    out = []
    for lab in sorted({d["label"] for d in dets}):
        ds = sorted((d for d in dets if d["label"] == lab), key=lambda d: -d["score"])
        groups = []
        for d in ds:
            p = np.array([d["forward"], d["left"]])
            for g in groups:
                if np.linalg.norm(np.median(g["pts"], 0) - p) < radius:
                    g["pts"].append(p); g["scores"].append(d["score"]); g["src"].append(d["range_src"])
                    break
            else:
                groups.append({"pts": [p], "scores": [d["score"]], "src": [d["range_src"]]})
        for g in groups:
            if len(g["pts"]) >= min_hits:
                P = np.array(g["pts"])
                med = np.median(P, 0)
                out.append({"label": lab, "forward": round(float(med[0]), 2), "left": round(float(med[1]), 2),
                            "hits": len(P), "best_score": round(max(g["scores"]), 3),
                            "spread_m": round(float(np.median(np.linalg.norm(P - med, axis=1))), 2),
                            "lidar_hits": int(sum(s == "lidar" for s in g["src"]))})
    return out


def pick_target(objs, level):
    chairs = [o for o in objs if label_noun(o["label"]) == "chair"]
    if not chairs:
        return None
    boxes = [o for o in objs if label_noun(o["label"]) == "toolbox"]
    if level in ("L2", "L3") and boxes:
        tb = max(boxes, key=lambda o: o["hits"])
        return min(chairs, key=lambda o: math.hypot(o["forward"] - tb["forward"], o["left"] - tb["left"]))
    return max(chairs, key=lambda o: o["hits"])


def finish(out, level, dets, map_pts, min_hits, path_xy):
    objs = cluster(dets, min_hits=min_hits)
    tgt = pick_target(objs, level)
    gt = {"level": level, "frame": "start frame: forward along the start heading, left positive, origin at the body "
                                    "center (LiDAR odometry)", "objects": objs,
          "target": tgt, "target_rule": "L2/L3: chair cluster nearest the toolbox; L0/L1: chair with most hits; "
                                        "Aidan confirms", "detections": len(dets),
          "held_out": "never read by phase2/real_dog_search.py; used only by phase2/score_real.py"}
    (out / "ground_truth.json").write_text(json.dumps(gt, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 9), dpi=130)
    if map_pts is not None and len(map_pts):
        ax.scatter(-map_pts[:, 1], map_pts[:, 0], s=0.5, c="k")
    if path_xy is not None and len(path_xy):
        ax.plot(-path_xy[:, 1], path_xy[:, 0], "-", c="orange", lw=1, label="dog path (survey walk)")
    cols = {"chair": "tab:blue", "toolbox": "tab:red", "can": "0.4", "table": "tab:purple"}
    for d in dets:
        ax.plot(-d["left"], d["forward"], ".", ms=2, c=cols.get(label_noun(d["label"]), "c"), alpha=0.4)
    for o in objs:
        is_t = tgt is not None and o is tgt
        ax.plot(-o["left"], o["forward"], "*" if is_t else "o", ms=16 if is_t else 10, mfc="none", mew=2,
                c="tab:green" if is_t else cols.get(label_noun(o["label"]), "c"))
        ax.annotate(f"{o['label'][2:]}{' (TARGET)' if is_t else ''}\n({o['forward']}, {o['left']}) n={o['hits']}",
                    (-o["left"], o["forward"]), fontsize=7, xytext=(6, 4), textcoords="offset points")
    ax.add_patch(plt.Rectangle((-0.15, -0.35), 0.3, 0.7, fc="orange", ec="k"))
    ax.set_aspect("equal"); ax.grid(lw=0.3)
    ax.set_xlabel("left of the start heading, m (left positive, drawn to the left)")
    ax.set_ylabel("forward from the start, m")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{-v:g}"))
    ax.set_title(f"survey {out.name}: {len(dets)} detections; clusters with at least {min_hits} hits", fontsize=8)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "survey.png"); plt.close(fig)
    print(json.dumps({"objects": objs, "target": tgt}, indent=1))
    print(f"folder: {out}")


class Recorded:
    """Test stand-in for the dog link: plays a recorded walk (poses, maps, camera) in real time."""

    def __init__(self, rec_dir, map_dir, tap):
        rec_dir, self.tap = Path(rec_dir), tap
        self.pose_listeners, self.voxel_listeners, self.record_dir = [], [], None
        self.odom = [json.loads(l) for l in open(rec_dir / "lidar_odom.jsonl")]
        self.frames = [json.loads(l) for l in open(rec_dir / "camera_frames.jsonl")]
        self.video = str(rec_dir / "camera.mp4")
        self.maps = sorted(Path(map_dir).glob("map_*.npz"))
        self.halt = threading.Event()

    def connect(self):
        ev = [(o["t_mono_ns"], "p", o) for o in self.odom] + [(f["t_mono_ns"], "f", f) for f in self.frames]
        ev += [(int(p.stem.split("_")[1]), "m", p) for p in self.maps]
        ev.sort(key=lambda e: e[0])
        self.ev = ev
        threading.Thread(target=self._play, daemon=True).start()

    def _play(self):
        cap = cv2.VideoCapture(self.video)
        t_first, w0 = self.ev[0][0], time.monotonic_ns()
        last = None
        for t, kind, o in self.ev:
            if self.halt.is_set():
                break
            delay = (t - t_first) - (time.monotonic_ns() - w0)
            if delay > 0:
                time.sleep(delay / 1e9)
            now = time.monotonic_ns()
            if kind == "p":
                last = (o["x"], o["y"], o["yaw"], o["z"])
                for fn in self.pose_listeners:
                    fn((now, 0), last)
            elif kind == "f":
                ok, fr = cap.read()
                if ok:
                    self.tap.put(now, fr[:, :, ::-1].copy())
            else:
                z = np.load(o)
                pose = tuple(float(v) for v in z["odom"])
                for fn in self.voxel_listeners:
                    fn((now, 0), z["points"], ((now, 0), pose))

    def close(self):
        self.halt.set()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hardware", action="store_true")
    ap.add_argument("--method", choices=["ap", "sta"], default="ap")
    ap.add_argument("--ip", default=None)
    ap.add_argument("--level", default="L1")
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--still-s", type=float, default=3.0)
    ap.add_argument("--hfov", type=float, default=74.9)
    ap.add_argument("--queries", default=QUERIES)
    ap.add_argument("--min-score", type=float, default=0.25)
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--max-range", type=float, default=6.0)
    ap.add_argument("--data-dir", default=str(Path.home() / "robot-team-data" / "phase2"))
    ap.add_argument("--replay", default=None)
    ap.add_argument("--from-recording", default=None, help="test: a stage 3 record/ folder (camera.mp4, "
                    "camera_frames.jsonl, lidar_odom.jsonl) played in real time instead of the dog")
    ap.add_argument("--from-maps", default=None, help="test: the matching maps/ folder (map_*.npz)")
    a = ap.parse_args()
    if a.replay:
        out = Path(a.replay)
        dets = [json.loads(l) for l in open(out / "detections.jsonl")]
        z = np.load(out / "maps.npz")
        finish(out, a.level if a.level != "L1" else json.load(open(out / "ground_truth.json"))["level"],
               dets, z["map_pts"], a.min_hits, z["path"])
        return
    if not a.from_recording:
        from hw.gate import require_hardware
        require_hardware(a.hardware, CHECKLIST, "Go2 X (read only: you walk it with the remote)")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(a.data_dir) / f"{stamp}_survey_{a.level}"
    (out / "frames").mkdir(parents=True, exist_ok=True)
    queries = [q.strip() for q in a.queries.split(";")]

    from perception.pins import OwlPinner
    det = OwlPinner().det
    tap = rv.FrameTap()
    if a.from_recording:
        real = Recorded(a.from_recording, a.from_maps, tap)
    else:
        from hw.go2_lidar import make_lidar_wireless
        rv.install_tap(tap)
        real = make_lidar_wireless(method=a.method, ip=a.ip)
    real.record_dir = out / "record"
    real.record_dir.mkdir(parents=True, exist_ok=True)
    poses = deque(maxlen=4000)                    # (t_mono_ns, x, y, yaw, z)
    latest_map = [None]
    map_keep = []

    def on_pose(t, p):
        poses.append((t[0], p[0], p[1], p[2], p[3]))
    real.pose_listeners.append(on_pose)

    last_keep = [0]

    def on_voxel(t, pts, pose):
        if pose is None:
            return
        latest_map[0] = (np.asarray(pts, float), pose[1])
        if t[0] - last_keep[0] > 1e9:
            last_keep[0] = t[0]
            map_keep.append(latest_map[0])
    real.voxel_listeners.append(on_voxel)

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    dets, start = [], None
    flog = open(out / "detections.jsonl", "w")

    def pose_at(t_ns):
        if not poses:
            return None
        best = min(poses, key=lambda p: abs(p[0] - t_ns))
        return best if abs(best[0] - t_ns) < 3e8 else None

    real.connect()
    t0 = time.monotonic()
    print(f"connected; keep the dog still for {a.still_s:.0f} s", flush=True)
    try:
        while time.monotonic() - t0 < a.still_s and not stop.is_set():
            time.sleep(0.1)
        if not poses:
            raise SystemExit("no LiDAR pose (is the dog standing?)")
        P = np.array([p[1:4] for p in list(poses)[-20:]])
        start = (float(np.median(P[:, 0])), float(np.median(P[:, 1])), float(np.median(P[:, 2])))
        print(f"start frame fixed; walk the dog around the area now ({a.seconds:.0f} s)", flush=True)
        f_px = None
        last_t, last_frame_save, last_print = None, 0, 0
        while time.monotonic() - t0 < a.still_s + a.seconds and not stop.is_set():
            t_ns, rgb = tap.get()
            if t_ns is None or t_ns == last_t or latest_map[0] is None:
                time.sleep(0.02)
                continue
            last_t = t_ns
            pz = pose_at(t_ns)
            if pz is None:
                continue
            H, W = rgb.shape[:2]
            f_px = (W / 2) / math.tan(math.radians(a.hfov) / 2)
            boxes, scores, labels = det.detect(rgb, queries)
            pts, mpose = latest_map[0]
            floor = mpose[3] - rv.BODY_HEIGHT_M
            sel = (pts[:, 2] > floor + rv.BAND[0]) & (pts[:, 2] < floor + 2.0)
            P2 = pts[sel, :2]
            _, x, y, yaw, _ = pz
            cam = np.array([x + CAM_AHEAD_M * math.cos(yaw), y + CAM_AHEAD_M * math.sin(yaw)])
            dd = P2 - cam
            rr, aa = np.hypot(dd[:, 0], dd[:, 1]), np.arctan2(dd[:, 1], dd[:, 0])
            n_new = 0
            for b, sc, lb in zip(boxes, scores, labels):
                if sc < a.min_score:
                    continue
                b = [float(v) for v in b]
                q = queries[int(lb)]
                noun = label_noun(q)
                u = 0.5 * (b[0] + b[2])
                brg = math.atan((W / 2 - u) / f_px)
                half = 0.5 * abs(math.atan((W / 2 - b[0]) / f_px) - math.atan((W / 2 - b[2]) / f_px))
                ray = yaw + brg
                m = (rr > 0.3) & (np.abs(rv.wrap(aa - ray)) < max(0.6 * half, math.radians(1.5)))
                r_l = float(rr[m].min()) if m.any() else None
                r_b = f_px * HEIGHTS[noun] / max(b[3] - b[1], 1.0) if noun in HEIGHTS else None
                if r_l is not None and r_l < 3.4 and (r_b is None or abs(r_l - r_b) < 0.5 * r_b + 0.5):
                    r, src = r_l, "lidar"
                elif r_b is not None:
                    r, src = r_b, "box height"
                else:
                    continue
                if r > a.max_range or (src == "box height" and (b[3] >= H - 2 or b[1] <= 1)):
                    continue                         # box cut by the frame's edge: its height gives no range
                w = cam + r * np.array([math.cos(ray), math.sin(ray)])
                fl = to_start(w, start)
                rec = {"t_mono_ns": int(t_ns), "label": q, "score": round(float(sc), 3), "box": [round(v) for v in b],
                       "range_m": round(r, 2), "range_src": src, "forward": round(float(fl[0]), 2),
                       "left": round(float(fl[1]), 2), "dog": [round(float(v), 2) for v in to_start([x, y], start)]}
                dets.append(rec); flog.write(json.dumps(rec) + "\n"); n_new += 1
            now = time.monotonic()
            if now - last_frame_save > 3.0:
                last_frame_save = now
                cv2.imwrite(str(out / "frames" / f"{int(now - t0):04d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if now - last_print > 10:
                last_print = now
                here = to_start([x, y], start)
                print(f"{now - t0:5.0f} s  dog at ({here[0]:.1f}, {here[1]:.1f})  detections {len(dets)}", flush=True)
    finally:
        flog.close()
        real.close()
    if start is None:
        return
    allp, path = [], []
    for pts, mp in map_keep:
        floor = mp[3] - rv.BODY_HEIGHT_M
        s = pts[(pts[:, 2] > floor + rv.BAND[0]) & (pts[:, 2] < floor + rv.BAND[1])]
        allp.append(to_start(s[:, :2], start))
    for p in poses:
        path.append(to_start([p[1], p[2]], start))
    map_pts = np.concatenate(allp) if allp else np.zeros((0, 2))
    if len(map_pts):
        map_pts = np.unique(np.round(map_pts / 0.05) * 0.05, axis=0)
    path = np.array(path) if path else np.zeros((0, 2))
    np.savez_compressed(out / "maps.npz", map_pts=map_pts, path=path, start=np.array(start))
    finish(out, a.level, dets, map_pts, a.min_hits, path)


if __name__ == "__main__":
    main()
