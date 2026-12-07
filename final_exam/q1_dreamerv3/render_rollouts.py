"""Render DreamerV3 evaluation rollouts (saved by evaluate.py) as top-down videos.

    python final_exam/q1_dreamerv3/render_rollouts.py final_exam/q1_dreamerv3/results/s0/rollouts \
        --out final_exam/q1_dreamerv3/results/s0/videos

One MP4 per rollout at real time (20 frames per second, one per 0.05 s control step), plus all_rollouts.mp4 with
every rollout in a row. Each frame: the room or corridor and its obstacles, the goal (green, 0.3 m tolerance),
the dog (blue circle, 0.35 m collision radius, white heading line), its path so far, the 32 LiDAR beams it
received at that step (orange, including the training noise), and the commanded velocities as bars. The last
frame of each rollout shows how it ended (reached the goal, collision, or timeout) and is held for 2 seconds.
"""
import argparse
import json
import sys
import math
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_writer import H264Writer  # noqa: E402

SIZE, PANEL = 720, 70
LIMITS = (0.5, 0.3, 0.8)
FPS = 20


def frame_maker(scene):
    w, d = scene["width"], scene["depth"]
    s = (SIZE - 40) / max(w, d)
    ox, oy = (SIZE - w * s) / 2, (SIZE - d * s) / 2

    def px(x, y):
        return int(round(ox + x * s)), int(round(SIZE - (oy + y * s)))

    bg = np.full((SIZE, SIZE, 3), 255, np.uint8)
    cv2.rectangle(bg, px(0, d), px(w, 0), (60, 60, 60), 3)
    for cx, cy, r in scene["cylinders"]:
        cv2.circle(bg, px(cx, cy), int(r * s), (140, 140, 140), -1)
    for cx, cy, yaw, hx, hy in scene["boxes"]:
        c, sn = math.cos(yaw), math.sin(yaw)
        pts = [px(cx + c * a - sn * b, cy + sn * a + c * b) for a, b in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
        cv2.fillPoly(bg, [np.array(pts, np.int32)], (140, 140, 140))
    cv2.circle(bg, px(*scene["goal"]), int(0.3 * s), (90, 180, 90), -1)
    return bg, px, s


def render(npz_path, vw_all, out_dir):
    z = np.load(npz_path)
    meta = json.loads(str(z["meta"]))
    bg, px, s = frame_maker(meta["scene"])
    pose, lidar, action = z["pose"], z["lidar"] * 4.0, z["action"]
    name = Path(npz_path).stem
    vw = H264Writer(str(out_dir / f"{name}.mp4"), FPS, (SIZE, SIZE + PANEL))
    angles = np.arange(32) * 2 * math.pi / 32
    img = None
    for t in range(len(pose)):
        img = np.full((SIZE + PANEL, SIZE, 3), 255, np.uint8)
        img[:SIZE] = bg
        x, y, yaw = pose[t]
        for a, r in zip(yaw + angles, lidar[t]):
            cv2.line(img, px(x, y), px(x + r * math.cos(a), y + r * math.sin(a)), (60, 160, 235), 1, cv2.LINE_AA)
        if t > 0:
            cv2.polylines(img, [np.array([px(*p[:2]) for p in pose[: t + 1]], np.int32)], False, (180, 110, 40), 2)
        cv2.circle(img, px(x, y), int(0.35 * s), (180, 110, 40), -1)
        cv2.line(img, px(x, y), px(x + 0.35 * math.cos(yaw), y + 0.35 * math.sin(yaw)), (255, 255, 255), 3)
        cv2.putText(img, f"DreamerV3, {meta['family']} scene {meta['seed']}   t = {t * 0.05:4.1f} s", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        for k, (lab, lim) in enumerate(zip(("vx", "vy", "wz"), LIMITS)):
            x0 = 20 + k * 235
            v = float(action[t][k])
            cv2.putText(img, f"{lab} {v * lim:+.2f}", (x0, SIZE + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            mid = x0 + 100
            cv2.rectangle(img, (x0, SIZE + 38), (x0 + 200, SIZE + 58), (220, 220, 220), -1)
            cv2.rectangle(img, (mid, SIZE + 38), (mid + int(v * 100), SIZE + 58), (180, 110, 40), -1)
        vw.write(img)
        vw_all.write(img)
    end = {"success": ("reached the goal", (40, 150, 40)), "collision": ("collision", (40, 40, 200)),
           "timeout": ("timeout (40 s)", (40, 120, 200))}[meta["outcome"]]
    cv2.putText(img, f"{end[0]}, {meta['time_s']:.1f} s", (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, end[1], 2,
                cv2.LINE_AA)
    for _ in range(FPS * 2):
        vw.write(img)
        vw_all.write(img)
    vw.release()
    return name, meta["outcome"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rollouts")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.rollouts).glob("*.npz"), key=lambda p: (p.stem.split("_")[1], p.stem))
    vw_all = H264Writer(str(out / "all_rollouts.mp4"), FPS, (SIZE, SIZE + PANEL))
    for f in files:
        print(*render(f, vw_all, out), flush=True)
    vw_all.release()


if __name__ == "__main__":
    main()
