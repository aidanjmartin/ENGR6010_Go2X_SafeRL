"""Record videos of the fine-tuned SmolVLA doing the room task in simulation (object search and approach).

Runs inside the Go2X_Tello_Team building simulation, with the same task, camera and policy server as its
held-out evaluation (building_sim/vla/evaluate.py), and the policy server from building_sim/vla/policy_server.py
already listening:

    cd ~/Go2X_Tello_Team/building_sim && source /opt/ros/jazzy/setup.bash
    ~/venvs/vla/bin/python vla/policy_server.py ~/vla_data/train_run1/checkpoints/009000/pretrained_model --port 6012 &
    python3 ~/ENGR6010_Go2X_SafeRL/final_exam/q2_vla/record_vla_episodes.py --port 6012 \
        --episodes 1:127:91038 1:136:91075 3:300:93000 1:146:91112 --out ~/ENGR6010_Go2X_SafeRL/final_exam/q2_vla/videos

Each episode reruns the held-out room, seed and chairs, so the scene matches the logged evaluation. SmolVLA samples
its action chunk (flow matching from noise), so a rerun can end differently from the logged run; each video's
caption and episodes.json report the rerun's own outcome.

Each video: left, the 320 x 240 front-camera image the policy received at its last decision (shown at 2x), with
the step, the chosen action and the action scores; right, a top-down map of the floor around the room (walls,
the dog's path so far and heading, the red target chair, the other chairs). One video frame per simulation tick.
"""
import argparse
import json
import math
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

import cv2
import numpy as np

BSIM = Path.home() / "Go2X_Tello_Team" / "building_sim"
sys.path.insert(0, str(BSIM))
from bsim.mission import MissionFail  # noqa: E402
from vla.gzcam import GzCam  # noqa: E402
from vla.task import ACTIONS, INSTRUCTION, RoomTask  # noqa: E402

MAP_PX = 480
COLORS = {"red": (40, 40, 220), "blue": (200, 90, 40), "green": (60, 160, 60), "yellow": (40, 200, 220),
          "black": (40, 40, 40), "white": (200, 200, 200)}


class TopDown:
    def __init__(self, fl, center_xy, span_m):
        self.fl, self.span = fl, span_m
        self.x0, self.y0 = center_xy[0] - span_m / 2, center_xy[1] - span_m / 2
        self.s = MAP_PX / span_m
        xs = self.x0 + (np.arange(MAP_PX) + 0.5) / self.s
        ys = self.y0 + (MAP_PX - np.arange(MAP_PX) - 0.5) / self.s
        gx, gy = np.meshgrid(xs, ys)
        r, c = fl.cell(np.stack([gx, gy], -1))
        ok = fl.inside(r, c)
        free = np.zeros(gx.shape, bool)
        free[ok] = fl.free[r[ok], c[ok]]
        self.bg = np.where(free[..., None], np.uint8(245), np.uint8(90)).repeat(3, 2).astype(np.uint8)

    def px(self, xy):
        return int((xy[0] - self.x0) * self.s), int(MAP_PX - (xy[1] - self.y0) * self.s)

    def draw(self, trail, pose, chairs, target):
        im = self.bg.copy()
        for ch in chairs:
            cv2.circle(im, self.px(ch["xy"]), max(3, int(0.25 * self.s)), COLORS.get(ch["color"], (120, 120, 120)), -1)
        cv2.drawMarker(im, self.px(target), (0, 0, 200), cv2.MARKER_STAR, 22, 2)
        if len(trail) > 1:
            cv2.polylines(im, [np.array([self.px(p) for p in trail], np.int32)], False, (200, 110, 30), 2)
        p = self.px(pose)
        q = self.px((pose[0] + 0.5 * math.cos(pose[2]), pose[1] + 0.5 * math.sin(pose[2])))
        cv2.circle(im, p, max(4, int(0.3 * self.s)), (200, 110, 30), -1)
        cv2.arrowedLine(im, p, q, (255, 255, 255), 2, tipLength=0.4)
        cv2.putText(im, f"1 m", (12, MAP_PX - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.line(im, (12, MAP_PX - 8), (12 + int(self.s), MAP_PX - 8), (0, 0, 0), 2)
        return im


def label(img, lines, y0=22):
    for i, (text, scale) in enumerate(lines):
        y = y0 + i * 24
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3)
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1)


def run(floor, room, seed, cam, conn, out_dir, fps):
    task = RoomTask(floor, room, seed)
    m = task.m
    chairs = m.world.chairs[floor]
    cam.set_chairs(chairs)
    trail, times = [m.dog.x.copy()], [0.0]
    orig_tick = m.tick
    t_start = m.t

    def tick(*a, **k):
        r = orig_tick(*a, **k)
        trail.append(m.dog.x.copy())
        times.append(m.t - t_start)
        return r

    m.tick = tick
    pts = np.array([trail[0][:2], task.chair] + [c["xy"] for c in chairs])
    center = (pts.min(0) + pts.max(0)) / 2
    span = float(max(np.ptp(pts, 0).max() + 4.0, 8.0))
    td = TopDown(m.fl, center, span)
    decisions = []                                   # (first trail index after the decision, image, action, scores)
    while not task.done:
        x = m.dog.x
        img = cam.render(x[0], x[1], x[2])
        st = [0.0] * 4
        st[task.prev] = 1.0
        conn.send({"image": img.tobytes(), "h": img.shape[0], "w": img.shape[1], "state": st, "task": INSTRUCTION,
                   "reset": task.steps == 0})
        rep = conn.recv()
        decisions.append((len(trail) - 1, img, rep["action"], rep.get("scores")))
        try:
            task.execute(rep["action"])
        except MissionFail:
            break
    success = bool(task.success())
    name = f"f{floor}_r{room}_s{seed}_{'success' if success else 'fail'}"
    W, H = 640 + MAP_PX, MAP_PX
    vw = cv2.VideoWriter(str(out_dir / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    bounds = [d[0] for d in decisions] + [len(trail)]
    for k, (start, img, act, scores) in enumerate(decisions):
        cam_px = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (640, 480), interpolation=cv2.INTER_NEAREST)
        lines = [(f"step {k + 1}: {ACTIONS[act]}", 0.7)]
        if scores:
            lines.append(("scores " + "  ".join(f"{a[0]}{s:+.2f}" for a, s in zip(ACTIONS, scores)), 0.45))
        label(cam_px, lines)
        label(cam_px, [(INSTRUCTION, 0.42)], y0=466)
        for i in range(start, max(start + 1, bounds[k + 1])):
            frame = np.zeros((H, W, 3), np.uint8)
            frame[:, :640] = cam_px
            mp = td.draw([p[:2] for p in trail[: i + 1]], trail[i], chairs, task.chair)
            label(mp, [(f"floor {floor}, room {room}, seed {seed}", 0.5),
                       (f"simulated time {times[i]:.1f} s", 0.45)])
            frame[:, 640:] = mp
            vw.write(frame)
    final = frame.copy()
    label(final, [(f"{'SUCCESS' if success else 'FAILED'}: gap to the red chair {task.gap():.2f} m, "
                   f"{len(decisions)} actions", 0.6)], y0=240)
    for _ in range(fps * 2):
        vw.write(final)
    vw.release()
    return {"floor": floor, "room": room, "seed": seed, "success": success, "gap_m": round(task.gap(), 2),
            "actions": len(decisions), "action_names": [ACTIONS[d[2]] for d in decisions],
            "stopped": bool(decisions and decisions[-1][2] == 3), "video": f"{name}.mp4"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=6012)
    ap.add_argument("--episodes", nargs="+", required=True, help="floor:room:seed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=15)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    conn = Client(("127.0.0.1", a.port), authkey=b"aeb-vla")
    eps = [(int(f), r, int(s)) for f, r, s in (e.split(":") for e in a.episodes)]
    results, cams = [], {}
    for floor, room, seed in eps:
        if floor not in cams:
            for c in cams.values():
                c.close()
            cams = {floor: GzCam(floor)}
        t0 = time.time()
        rec = run(floor, room, seed, cams[floor], conn, out, a.fps)
        rec["wall_s"] = round(time.time() - t0, 1)
        results.append(rec)
        print(rec, flush=True)
        (out / "episodes.json").write_text(json.dumps(results, indent=1))
    for c in cams.values():
        c.close()


if __name__ == "__main__":
    main()
