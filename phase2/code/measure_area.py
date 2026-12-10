"""Measure the Phase 2 search area with the dog's own sensors, read only (no stand, no Move, no StopMove).

Connects over the dog's hotspot (or the router with --method sta --ip), records --seconds of LiDAR voxel maps,
LiDAR odometry and the front camera, then:
  - top-down picture in the dog's start frame (forward up, left to the left; origin = body center, as
    phase2/real_dog_search.py's poses): obstacle-band points (0.2 to 0.8 m above the floor: what the walking
    clearance sees), high points (0.8 to 2.0 m: walls, couch backs, column), the 74.9 degree camera wedge;
  - OWLv2 on the last camera frame for each --phrases entry; each box's bearing from its column, its range from
    the LiDAR along that bearing (within the 3.2 m LiDAR map) and, for chairs and tables, from the box height
    (config/perception.yaml object heights: chair 0.85 m, table 0.75 m);
  - free path along the heading (obstacle band within 0.3 m of the center line, from the body front) and the
    nearest obstacle in 15 degree sectors.
Output: <data-dir>/<UTC>_measure/: camera.jpg (boxes), topdown.png, measure.json, record/camera.mp4.

    cd ~/Go2X_Tello_Team && source .venv/bin/activate
    python phase2/measure_area.py --hardware --seconds 8
"""
import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_dog_vla as rv  # noqa: E402  (puts the team repo on sys.path)

CAM_AHEAD_M = 0.30          # as real_dog_search.py
HEIGHTS = {"chair": 0.85, "table": 0.75}
CHECKLIST = [
    "Read only: this script connects, subscribes and asks the motion-switcher query; it sends no stand, Move, "
    "StopMove or Damp.",
    "The dog stands still on the start mark, facing the search area (the LiDAR map stops while it lies down).",
    "Nobody stands in front of the dog during the recording.",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hardware", action="store_true")
    ap.add_argument("--method", choices=["ap", "sta"], default="ap")
    ap.add_argument("--ip", default=None)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--hfov", type=float, default=74.9)
    ap.add_argument("--phrases", default="blue chair;red toolbox;trash can;table;couch")
    ap.add_argument("--data-dir", default=str(Path.home() / "robot-team-data" / "phase2"))
    ap.add_argument("--replay", default=None, help="a raw.npz from an earlier run: analyze it, no dog")
    a = ap.parse_args()
    if a.replay is None:
        from hw.gate import require_hardware
        require_hardware(a.hardware, CHECKLIST, "Go2 X (read only: no motion request is sent)")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(a.data_dir) / f"{stamp}_measure"
    out.mkdir(parents=True, exist_ok=True)

    from perception.pins import OwlPinner
    pinner = OwlPinner()                                     # load before the dog is touched
    if a.replay is not None:
        z = np.load(a.replay)
        maps = [(z[k], tuple(z["pose"])) for k in sorted(k for k in z.files if k.startswith("pts"))]
        analyze(a, out, stamp, pinner, maps, z["rgb"], None)
        return
    from hw.go2_lidar import make_lidar_wireless
    tap = rv.FrameTap()
    rv.install_tap(tap)
    real = make_lidar_wireless(method=a.method, ip=a.ip)
    real.record_dir = out / "record"
    real.record_dir.mkdir(parents=True, exist_ok=True)
    maps = []

    def on_voxel(t, pts, pose):
        if pose is not None:
            maps.append((np.asarray(pts, float), pose[1]))
            del maps[:-12]
    real.voxel_listeners.append(on_voxel)
    battery = None
    real.connect()
    try:
        t_end = time.monotonic() + a.seconds
        while time.monotonic() < t_end:
            time.sleep(0.2)
        t_ns, rgb = tap.get()
        try:
            st = real.state()
            battery = getattr(st, "battery_pct", None)
        except Exception:
            pass
    finally:
        real.close()
    if not maps:
        raise SystemExit("no LiDAR map with a pose arrived (is the dog standing?)")
    if rgb is None:
        raise SystemExit("no camera frame arrived")
    np.savez_compressed(out / "raw.npz", rgb=rgb, pose=np.array(maps[-1][1]),
                        **{f"pts{i}": m[0] for i, m in enumerate(maps[-4:])})
    analyze(a, out, stamp, pinner, maps, rgb, battery)


def analyze(a, out, stamp, pinner, maps, rgb, battery):

    # ---- LiDAR in the start frame (last map's pose; the dog stood still)
    pose = maps[-1][1]                                       # (x, y, yaw, z)
    x0, y0, yaw0, z0 = pose
    floor = z0 - rv.BODY_HEIGHT_M
    pts = np.concatenate([m[0] for m in maps[-4:]])
    d = pts[:, :2] - [x0, y0]
    c, s = math.cos(yaw0), math.sin(yaw0)
    fwd, left = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
    h = pts[:, 2] - floor
    band = (h > rv.BAND[0]) & (h < rv.BAND[1])
    high = (h >= rv.BAND[1]) & (h < 2.0)

    def lidar_range(bearing, half):                          # from the camera, obstacle band or high
        dx, dy = fwd - CAM_AHEAD_M, left
        r, ang = np.hypot(dx, dy), np.arctan2(dy, dx)
        m = (band | high) & (r > 0.3) & (np.abs(ang - bearing) < half)
        return float(r[m].min()) if m.any() else None

    m = band & (fwd > rv.BODY_FRONT_M) & (np.abs(left) < rv.FRONT_HALF_WIDTH_M)
    free_path = float(fwd[m].min() - rv.BODY_FRONT_M) if m.any() else None
    sectors = []
    r_all, a_all = np.hypot(fwd, left), np.degrees(np.arctan2(left, fwd))
    for lo in range(-90, 90, 15):
        mm = band & (a_all >= lo) & (a_all < lo + 15) & (r_all > 0.4)
        sectors.append({"deg": [lo, lo + 15], "nearest_m": round(float(r_all[mm].min()), 2) if mm.any() else None})

    # ---- detections on the last frame
    H, W = rgb.shape[:2]
    f = (W / 2) / math.tan(math.radians(a.hfov) / 2)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    objs = []
    colors = [(255, 128, 0), (0, 0, 255), (0, 200, 0), (200, 0, 200), (0, 200, 255)]
    for k, phrase in enumerate(p.strip() for p in a.phrases.split(";")):
        boxes, scores, noun = pinner.boxes(rgb, phrase)
        for b, sc in zip(boxes, scores):
            b = [float(v) for v in b]
            u = 0.5 * (b[0] + b[2])
            bearing = math.atan((W / 2 - u) / f)
            half = 0.5 * abs(math.atan((W / 2 - b[0]) / f) - math.atan((W / 2 - b[2]) / f))
            r_l = lidar_range(bearing, max(half * 0.6, math.radians(1.5)))
            r_b = f * HEIGHTS[noun] / max(b[3] - b[1], 1.0) if noun in HEIGHTS else None
            r = r_l if r_l is not None and (r_b is None or abs(r_l - r_b) < 0.5 * r_b + 0.5) else r_b
            o = {"phrase": phrase, "score": round(float(sc), 3), "box": [round(float(v)) for v in b],
                 "bearing_deg_left": round(math.degrees(bearing), 1),
                 "range_lidar_m": None if r_l is None else round(r_l, 2),
                 "range_boxheight_m": None if r_b is None else round(r_b, 2),
                 "range_used": None if r is None else ("lidar" if r == r_l else "box height")}
            if r is not None:
                o["forward_m"] = round(CAM_AHEAD_M + r * math.cos(bearing), 2)
                o["left_m"] = round(r * math.sin(bearing), 2)
            objs.append(o)
            col = colors[k % len(colors)]
            cv2.rectangle(bgr, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 3)
            lab = f"{phrase} {sc:.2f}" + (f" ({o['forward_m']},{o['left_m']})" if "forward_m" in o else "")
            cv2.putText(bgr, lab, (int(b[0]), max(int(b[1]) - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    cv2.imwrite(str(out / "camera.jpg"), bgr)

    # ---- top-down picture
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 9), dpi=120)
    sel = r_all < 6.0
    ax.scatter(-left[sel & high], fwd[sel & high], s=1, c="0.6", label="0.8 to 2.0 m above floor")
    ax.scatter(-left[sel & band], fwd[sel & band], s=2, c="k", label="0.2 to 0.8 m (walking clearance band)")
    for sg in (+1, -1):
        ang = sg * math.radians(a.hfov / 2)
        ax.plot([0, -6 * math.sin(ang)], [CAM_AHEAD_M, CAM_AHEAD_M + 6 * math.cos(ang)], "b--", lw=0.8)
    ax.add_patch(plt.Rectangle((-0.15, -0.35), 0.3, 0.7, fc="orange", ec="k"))
    ax.add_patch(plt.Circle((0, 0), 3.2, fill=False, ls=":", ec="r"))
    for k, o in enumerate(objs):
        if "forward_m" in o:
            ax.plot(-o["left_m"], o["forward_m"], "o", ms=8, mfc="none", mew=2, color="C%d" % (k % 10))
            ax.annotate(f"{o['phrase']} ({o['forward_m']}, {o['left_m']})", (-o["left_m"], o["forward_m"]),
                        fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlim(-4, 4); ax.set_ylim(-1.5, 7.5); ax.set_aspect("equal"); ax.grid(True, lw=0.4)
    ax.set_xticks(np.arange(-4, 4.1, 0.5)); ax.set_yticks(np.arange(-1.5, 7.6, 0.5))
    ax.set_xticklabels([f"{-v:g}" for v in np.arange(-4, 4.1, 0.5)], fontsize=6)
    ax.tick_params(labelsize=6)
    ax.set_xlabel("left of the heading, m (positive to the left)"); ax.set_ylabel("forward, m (body center = 0)")
    ax.set_title(f"dog's LiDAR at the start ({stamp}); red circle: 3.2 m map edge; blue: camera view", fontsize=8)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "topdown.png"); plt.close(fig)

    res = {"stamp": stamp, "pose_odom_xyyawz": [float(v) for v in pose], "maps": len(maps), "battery": battery,
           "frame_px": [W, H], "hfov_deg": a.hfov, "free_path_from_body_front_m": free_path,
           "sectors_obstacle_band": sectors, "objects": objs,
           "frame": "forward along the start heading, left positive, origin at the body center; body front at "
                    f"{rv.BODY_FRONT_M} m, camera at {CAM_AHEAD_M} m"}
    (out / "measure.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("free_path_from_body_front_m", "objects")}, indent=1, default=float))
    print(f"folder: {out}")


if __name__ == "__main__":
    main()
