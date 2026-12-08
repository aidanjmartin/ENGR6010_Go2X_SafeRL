"""Measure the Go2 X front camera's horizontal field of view from recorded walks (no robot needed).

During an in-place turn the scene near the image center shifts sideways by about f * (yaw change) pixels, where f
is the focal length in pixels. This script takes the Stage 3 recordings (record/camera.mp4, camera_frames.jsonl and
lidar_odom.jsonl, all stamped with time.monotonic_ns()), keeps the frame pairs where the dog turns steadily in place,
tracks corners in the middle half of the image with Lucas-Kanade optical flow, and divides the median horizontal
shift by the odometry yaw change. The field of view is then 2 * atan(width / 2 / f).

    python final_exam/q2_vla/measure_hfov.py ~/robot-team-data/stage3/*_record [--out results/hfov.json]
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

MIN_RATE = 0.3        # rad/s: turning
MAX_SPEED = 0.08      # m/s: in place
RATE_STEADY = 0.25    # relative change of the yaw rate across the pair window
MIN_PAIRS = 10        # a recording counts only with at least this many turn pairs


def load(rec):
    fr = [json.loads(s) for s in open(rec / "camera_frames.jsonl")]
    od = [json.loads(s) for s in open(rec / "lidar_odom.jsonl")]
    t_od = np.array([o["t_mono_ns"] for o in od]) / 1e9
    yaw = np.unwrap(np.array([o["yaw"] for o in od]))
    xy = np.array([[o["x"], o["y"]] for o in od])
    return fr, t_od, yaw, xy


def pairs(rec):
    fr, t_od, yaw, xy = load(rec)
    if len(t_od) < 10 or not fr:
        return fr, []
    t_fr = np.array([f["t_mono_ns"] for f in fr]) / 1e9
    ok = (t_fr > t_od[0] + 0.2) & (t_fr < t_od[-1] - 0.2)
    yaw_f = np.interp(t_fr, t_od, yaw)
    x_f, y_f = np.interp(t_fr, t_od, xy[:, 0]), np.interp(t_fr, t_od, xy[:, 1])
    keep = []
    for i in range(1, len(fr) - 2):
        if not (ok[i - 1] and ok[i + 2]):
            continue
        dt = t_fr[i + 1] - t_fr[i]
        if dt <= 0.02 or dt > 0.2:
            continue
        r0 = (yaw_f[i] - yaw_f[i - 1]) / (t_fr[i] - t_fr[i - 1])
        r1 = (yaw_f[i + 1] - yaw_f[i]) / dt
        r2 = (yaw_f[i + 2] - yaw_f[i + 1]) / (t_fr[i + 2] - t_fr[i + 1])
        v = math.hypot(x_f[i + 1] - x_f[i], y_f[i + 1] - y_f[i]) / dt
        if abs(r1) < MIN_RATE or v > MAX_SPEED:
            continue
        if max(abs(r0 - r1), abs(r2 - r1)) > RATE_STEADY * abs(r1):
            continue
        keep.append((i, yaw_f[i + 1] - yaw_f[i]))
    return fr, keep


def measure(rec):
    fr, keep = pairs(rec)
    if not keep:
        return None, []
    want = {i for i, _ in keep} | {i + 1 for i, _ in keep}
    cap = cv2.VideoCapture(str(rec / "camera.mp4"))
    gray, k = {}, 0
    while k <= max(want):
        ok, img = cap.read()
        if not ok:
            break
        if k in want:
            gray[k] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        k += 1
    w = fr[0]["w"]
    out = []
    for i, dyaw in keep:
        if i not in gray or i + 1 not in gray:
            continue
        g0, g1 = gray[i], gray[i + 1]
        h, wi = g0.shape
        mask = np.zeros_like(g0)
        mask[int(0.1 * h):int(0.9 * h), int(0.25 * wi):int(0.75 * wi)] = 255
        p0 = cv2.goodFeaturesToTrack(g0, 200, 0.01, 8, mask=mask)
        if p0 is None or len(p0) < 15:
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=3)
        st = st.ravel() == 1
        if st.sum() < 15:
            continue
        dx = (p1[st, 0, 0] - p0[st, 0, 0]) * (w / wi)
        f = float(np.median(dx)) / dyaw
        if f > 0:            # turning left (yaw up) moves the scene right in the image
            out.append(f)
    return w, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    allf, per, width = [], {}, None
    for r in a.records:
        rec = Path(r).expanduser()
        if not (rec / "lidar_odom.jsonl").exists():
            continue
        w, fs = measure(rec)
        if len(fs) >= MIN_PAIRS:
            width = w
            per[rec.name] = {"pairs": len(fs), "f_px_median": round(float(np.median(fs)), 1)}
            allf += fs
            print(rec.name, per[rec.name], flush=True)
    if not allf:
        raise SystemExit("no in-place turn found")
    f = np.array(allf)
    q1, med, q3 = np.percentile(f, [25, 50, 75])
    hfov = lambda fp: math.degrees(2 * math.atan(width / 2 / fp))  # noqa: E731
    res = {"width_px": width, "pairs": len(f), "recordings": len(per), "f_px": {"q1": round(q1, 1),
           "median": round(med, 1), "q3": round(q3, 1)},
           "hfov_deg": {"median": round(hfov(med), 1), "from_q3": round(hfov(q3), 1), "from_q1": round(hfov(q1), 1)},
           "per_recording": per,
           "method": "median horizontal Lucas-Kanade shift in the middle half of the image over the odometry yaw "
                     f"change, frame pairs turning at least {MIN_RATE} rad/s, under {MAX_SPEED} m/s, steady rate"}
    print(json.dumps({k: v for k, v in res.items() if k != "per_recording"}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
