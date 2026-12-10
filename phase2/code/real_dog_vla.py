"""Run the fine-tuned SmolVLA on the real Go2 X: find the red chair in a room and stop in front of it.

The policy is the one evaluated in simulation (Go2X_Tello_Team track C, checkpoint 009000): it reads the dog's
front-camera image, the instruction and its previous action, and picks one mid-level action. This script runs the
same loop on the robot:

  forward  walk up to 0.75 m straight ahead (0.5 or 0.3 m when the LiDAR shows less room; no step under 0.3 m)
  left     turn 30 degrees left in place;  right: 30 degrees right
  stop     end the run

Robot side, all from Go2X_Tello_Team (TEAM_DIR, default ~/Go2X_Tello_Team), run in its .venv:
  - the link: hw/go2_lidar.py make_lidar_wireless (sport-mode state, LiDAR voxel map, front camera over WebRTC),
    wrapped in team/live.py LiveDog, so every command passes SafeRL's SafeRobot (clamps, rate limits, state
    watchdog) and ANY KEY in this terminal stops the dog (zero velocity, then StopMove);
  - shadow mode (--dog shadow-ap): the real link, camera and timing, a simulated body (hw/shadow_dog.py), no motion
    request sent. Run this first;
  - the camera recording of hw/dog_record.py (camera.mp4 with frame stamps), with a tap that keeps the newest frame.
Policy side: building_sim/vla/policy_server.py in ~/venvs/vla, on a local socket (start it first, see README).

Image: the newest camera frame newer than the end of the last action, center-cropped to the simulated camera's
90 degree horizontal view when --real-hfov is given (else the full width), cut to 4:3 and resized to 320 x 240.
Motion: forward at 0.3 m/s (the slowest speed the dog walks reliably on Stage 3 hardware) with heading hold,
until odometry shows the step length; turns at 1.2 rad/s (the Stage 3 in-place turn floor) until 27 degrees of
the 30, less the expected coast (measured speed times 0.35 s), have turned. Forward steps stop early if LiDAR points 0.2 to 0.8 m above the
floor appear within 0.35 m ahead of the body's front.

    # on basengd, dog on its hotspot, policy server running:
    cd ~/Go2X_Tello_Team && source .venv/bin/activate
    python ~/ENGR6010_Go2X_SafeRL/final_exam/q2_vla/real_dog_vla.py --hardware --dog shadow-ap      # no motion
    python ~/ENGR6010_Go2X_SafeRL/final_exam/q2_vla/real_dog_vla.py --hardware --dog wireless-ap    # it walks
    python ~/ENGR6010_Go2X_SafeRL/final_exam/q2_vla/real_dog_vla.py --dog mock --test-video <camera.mp4>  # no robot

Output in <data-dir>/<stamp>_vla_room/: header.json, decisions.jsonl (one line per action: step, action, scores,
odometry pose, forward length, clearance, frame age, and the decision's and its camera frame's
time.monotonic_ns(), the clock camera_frames.jsonl uses), inputs/step_NNN.jpg (the exact 320 x 240 policy input) and
record/camera.mp4 (the full camera stream) for the video; make_run_video.py puts them together.
"""
import argparse
import json
import math
import os
import queue
import sys
import threading
import time
from datetime import datetime, timezone
from multiprocessing.connection import Client
from pathlib import Path

import cv2
import numpy as np

TEAM = Path(os.environ.get("TEAM_DIR", Path.home() / "Go2X_Tello_Team"))
sys.path.insert(0, str(TEAM))

ACTIONS = ["forward", "left", "right", "stop"]
INSTRUCTION = "Go into the room, find the red chair, and stop in front of it."
SIM_HFOV_DEG = 90.0
STEPS_M = (0.75, 0.5, 0.3)
FWD_SPEED, TURN_RATE = 0.3, 1.2
TURN_RAD = math.radians(30)
BODY_FRONT_M, FRONT_HALF_WIDTH_M, MARGIN_M = 0.35, 0.3, 0.35
BODY_HEIGHT_M, BAND = 0.40, (0.2, 0.8)       # floor = odometry z - 0.40 m; obstacle band as hw/go2_lidar.py
COAST_S = 0.35   # the velocity response's lag plus dead time: the dog keeps moving about this long after a zero
                 # command, so a step ends when traveled + speed * COAST_S reaches its length

REAL_CHECKLIST = [
    "The red chair is in the room; the dog starts outside the room's door, facing in, as in simulation.",
    "Someone stands near the dog with the Go2 handheld remote the whole run.",
    "ANY KEY in this terminal stops the dog (zero velocity, then StopMove). Press a key before driving with the "
    "remote: over the hotspot the PC cannot see the remote's sticks.",
    "Forward steps are at most 0.75 m at 0.3 m/s; turns are 30 degrees at 1.2 rad/s; at most --max-actions actions.",
    "The PC's dog interface is joined to the dog's hotspot, and the policy server is running.",
]


# ---------------------------------------------------------------------------------------------------- camera
class FrameTap:
    """The newest camera frame as RGB, with its arrival time (time.monotonic_ns())."""

    def __init__(self):
        self._lock = threading.Lock()
        self.t_ns, self.rgb = None, None

    def put(self, t_ns, rgb):
        with self._lock:
            self.t_ns, self.rgb = t_ns, rgb

    def get(self):
        with self._lock:
            return self.t_ns, self.rgb


def install_tap(tap):
    """Make hw/dog_record.py's recorder also hand each frame to the tap (it is created inside connect())."""
    import hw.dog_record as dr

    class TapRecorder(dr.DogCameraRecorder):
        async def _on_track(self, track):
            while not self._stop.is_set():
                try:
                    frame = await track.recv()
                except Exception:
                    return
                t = (time.monotonic_ns(), time.time_ns())
                self.received += 1
                try:
                    tap.put(t[0], frame.to_ndarray(format="rgb24"))
                except Exception:
                    pass
                try:
                    self.q.put_nowait((t, frame))
                except queue.Full:
                    self.dropped += 1

    dr.DogCameraRecorder = TapRecorder


def play_video(tap, path, stop):
    """Test source: frames from a recorded camera.mp4 at their recorded rate."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 14.0
    while not stop.is_set():
        ok, bgr = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        tap.put(time.monotonic_ns(), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        time.sleep(1.0 / fps)


def to_policy_image(rgb, real_hfov_deg=None):
    h, w = rgb.shape[:2]
    cw = w
    if real_hfov_deg:
        cw = int(round(w * math.tan(math.radians(SIM_HFOV_DEG / 2)) / math.tan(math.radians(real_hfov_deg / 2))))
        cw = min(cw, w)
    ch = int(round(cw * 3 / 4))
    if ch > h:
        ch, cw = h, int(round(h * 4 / 3))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return cv2.resize(rgb[y0:y0 + ch, x0:x0 + cw], (320, 240), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------------------------------- LiDAR
class FrontClearance:
    """Distance from the body's front to the nearest LiDAR obstacle point straight ahead, from the voxel map."""

    def __init__(self):
        self.value, self.t = None, None

    def __call__(self, t, pts, latest_pose):
        if latest_pose is None:
            return
        x, y, yaw, z = latest_pose[1][:4]
        p = np.asarray(pts, float)
        floor = z - BODY_HEIGHT_M
        p = p[(p[:, 2] > floor + BAND[0]) & (p[:, 2] < floor + BAND[1])]
        dx, dy = p[:, 0] - x, p[:, 1] - y
        c, s = math.cos(yaw), math.sin(yaw)
        bx, by = c * dx + s * dy, -s * dx + c * dy
        ahead = bx[(bx > BODY_FRONT_M) & (np.abs(by) < FRONT_HALF_WIDTH_M)] - BODY_FRONT_M
        self.value = float(ahead.min()) if ahead.size else float("inf")
        self.t = time.monotonic()

    def get(self, max_age_s=1.5):
        if self.t is None or time.monotonic() - self.t > max_age_s:
            return None
        return self.value


# ---------------------------------------------------------------------------------------------------- motion
def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def wait_pose(dog, timeout=2.0):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        o = dog.odom()
        if o is not None:
            return o[1:]
        time.sleep(0.02)
    raise RuntimeError("no odometry")


def settle(dog, s=0.4):
    dog.send_velocity(0.0, 0.0, 0.0)
    time.sleep(s)


def forward(dog, clearance, length, timeout_pad=3.0):
    x0, y0, yaw0 = wait_pose(dog)
    t_end = time.monotonic() + length / FWD_SPEED + timeout_pad
    reason = "timeout"
    prev = (time.monotonic(), 0.0)
    while time.monotonic() < t_end and not dog.stopped:
        x, y, yaw = wait_pose(dog)
        d, now = math.hypot(x - x0, y - y0), time.monotonic()
        speed = max(0.0, (d - prev[1]) / max(now - prev[0], 1e-3))
        prev = (now, d)
        if d + speed * COAST_S >= length:
            reason = "done"
            break
        c = clearance.get() if clearance is not None else None
        if c is not None and c < MARGIN_M:
            reason = "obstacle"
            break
        dog.send_velocity(FWD_SPEED, 0.0, float(np.clip(1.5 * wrap(yaw0 - yaw), -0.5, 0.5)))
        time.sleep(0.05)
    settle(dog)
    x, y, _ = wait_pose(dog)
    return reason, math.hypot(x - x0, y - y0)


def turn(dog, sign, timeout=3.0):
    _, _, yaw0 = wait_pose(dog)
    t_end = time.monotonic() + timeout
    reason = "timeout"
    prev = (time.monotonic(), 0.0)
    while time.monotonic() < t_end and not dog.stopped:
        _, _, yaw = wait_pose(dog)
        turned, now = abs(wrap(yaw - yaw0)), time.monotonic()
        rate = max(0.0, (turned - prev[1]) / max(now - prev[0], 1e-3))
        prev = (now, turned)
        if turned + rate * COAST_S >= TURN_RAD:
            reason = "done"
            break
        dog.send_velocity(0.0, 0.0, sign * TURN_RATE)
        time.sleep(0.05)
    settle(dog)
    _, _, yaw = wait_pose(dog)
    return reason, math.degrees(wrap(yaw - yaw0))


def step_length(clearance):
    c = clearance.get() if clearance is not None else float("inf")
    if c is None:
        return None                                   # no fresh LiDAR: do not walk blind
    for L in STEPS_M:
        if c >= L + MARGIN_M:
            return L
    return 0.0


# ---------------------------------------------------------------------------------------------------- main
def build_dog(a, out):
    from team.live import LiveDog
    real = clearance = None
    if a.dog == "mock":
        from go2x.robot.mock import MockRobot
        backend = MockRobot()
    else:
        from hw.gate import require_hardware
        from hw.go2_lidar import make_lidar_wireless
        method = a.dog.split("-")[1]
        if a.dog.startswith("shadow"):
            from hw.mission import SHADOW_CHECKLIST
            require_hardware(a.hardware, SHADOW_CHECKLIST, "Go2 X (shadow mode: no motion request is sent)")
        else:
            require_hardware(a.hardware, REAL_CHECKLIST, "Go2 X (it will walk)")
        real = make_lidar_wireless(method=method, ip=a.dog_ip)
        real.record_dir = out / "record"
        real.record_dir.mkdir(parents=True, exist_ok=True)
        batt = {"first": None, "last": None}                 # Dec 10: logging only (low state's bms_state.soc)

        def _battery(data, path=out / "battery.json"):
            soc = (data.get("bms_state") or {}).get("soc")
            if soc is None:
                return
            first = batt["first"] is None
            if first:
                batt["first"] = soc
            if first or soc != batt["last"]:
                batt["last"] = soc
                path.write_text(json.dumps({"soc_first_pct": batt["first"], "soc_last_pct": soc}))
            batt["last"] = soc
        real.add_low_state_listener(_battery)
        clearance = FrontClearance()
        real.voxel_listeners.append(clearance)
        from twin_record import attach                   # LiDAR odometry and maps for twin_replay.py (logging only)
        attach(real, out)
        backend = real
        if a.dog.startswith("shadow"):
            from hw.shadow_dog import ShadowDogBackend
            backend = ShadowDogBackend(real, home_pose=(0.0, 0.0, 0.0), out_dir=out / "shadow_dog")
    dog = LiveDog(backend, data_dir=str(out), script="vla_room", listen_keys=a.dog != "mock")
    if real is not None and hasattr(real, "remote_active") and not a.dog.startswith("shadow"):
        dog.yield_fn = real.remote_active
    return dog, clearance


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dog", choices=["mock", "shadow-ap", "shadow-sta", "wireless-ap", "wireless-sta"], required=True)
    ap.add_argument("--hardware", action="store_true")
    ap.add_argument("--dog-ip", default=None)
    ap.add_argument("--port", type=int, default=6011)
    ap.add_argument("--real-hfov", type=float, default=None, help="the dog camera's horizontal view, degrees")
    ap.add_argument("--max-actions", type=int, default=60)
    ap.add_argument("--t-max", type=float, default=240.0)
    ap.add_argument("--test-video", default=None, help="with --dog mock: frames from this camera.mp4")
    ap.add_argument("--data-dir", default=str(Path.home() / "robot-team-data" / "vla_room"))
    a = ap.parse_args()
    if a.dog.endswith("-sta") and not a.dog_ip:
        raise SystemExit(f"--dog {a.dog} needs --dog-ip")
    if a.dog == "mock" and not a.test_video:
        raise SystemExit("--dog mock needs --test-video (there is no camera)")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(a.data_dir) / f"{stamp}_vla_room"
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    (out / "header.json").write_text(json.dumps({"args": vars(a), "instruction": INSTRUCTION, "actions": ACTIONS,
                                                 "start_utc": stamp}, indent=1))
    conn = Client(("127.0.0.1", a.port), authkey=b"aeb-vla")      # fails here, before the dog, if no server
    tap = FrameTap()
    stop_video = threading.Event()
    if a.dog == "mock":
        threading.Thread(target=play_video, args=(tap, a.test_video, stop_video), daemon=True).start()
    else:
        install_tap(tap)
    dog, clearance = build_dog(a, out)
    log = open(out / "decisions.jsonl", "w")
    prev, t0, n = 3, time.monotonic(), 0
    end_reason = "max actions"
    try:
        dog.start(stand=True)
        last_end_ns = time.monotonic_ns()
        while n < a.max_actions:
            if dog.stopped:
                end_reason = "stopped by the safety layer or a key"
                break
            if time.monotonic() - t0 > a.t_max:
                end_reason = "time limit"
                break
            t_wait = time.monotonic() + 3.0
            while True:
                t_ns, rgb = tap.get()
                if t_ns is not None and t_ns > last_end_ns:
                    break
                if time.monotonic() > t_wait:
                    raise RuntimeError("no fresh camera frame for 3 s")
                time.sleep(0.02)
            img = to_policy_image(rgb, a.real_hfov)
            cv2.imwrite(str(out / "inputs" / f"step_{n:03d}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            state = [0.0] * 4
            state[prev] = 1.0
            conn.send({"image": img.tobytes(), "h": 240, "w": 320, "state": state, "task": INSTRUCTION})
            rep = conn.recv()
            act = int(rep["action"])
            rec = {"step": n, "t_s": round(time.monotonic() - t0, 2), "t_mono_ns": time.monotonic_ns(),
                   "frame_t_mono_ns": int(t_ns), "action": ACTIONS[act],
                   "scores": [round(float(v), 3) for v in rep["scores"]],
                   "frame_age_s": round((time.monotonic_ns() - t_ns) / 1e9, 3), "pose_odom": list(wait_pose(dog)),
                   "clearance_m": clearance.get() if clearance is not None else None}
            if ACTIONS[act] == "stop":
                end_reason = "policy chose stop"
                log.write(json.dumps(rec) + "\n")
                break
            if ACTIONS[act] == "forward":
                L = step_length(clearance) if clearance is not None else STEPS_M[0]
                rec["step_m"] = L
                if L is None:
                    rec["result"] = "no fresh LiDAR, no step"
                elif L > 0:
                    rec["result"], rec["moved_m"] = forward(dog, clearance, L)
                else:
                    rec["result"] = "blocked ahead, no step"
                    settle(dog, 1.0)
            else:
                rec["result"], rec["turned_deg"] = turn(dog, 1.0 if ACTIONS[act] == "left" else -1.0)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
            prev, n = act, n + 1
            last_end_ns = time.monotonic_ns()
    finally:
        stop_video.set()
        try:
            dog.stop_move()
        finally:
            dog.close()
            log.close()
            summary = {"end_reason": end_reason, "actions": n, "duration_s": round(time.monotonic() - t0, 1),
                       "t0_mono_ns": int(t0 * 1e9),
                       "folder": str(out)}
            (out / "summary.json").write_text(json.dumps(summary, indent=1))
            print(summary, flush=True)


if __name__ == "__main__":
    main()
