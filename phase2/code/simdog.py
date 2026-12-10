"""Simulated dog backend for phase2/real_dog_search.py (--dog sim): the same decision code as the real dog, run on a
simulated clock against an AEB room with the Phase 2 objects.

  SimClock     replaces the time module inside real_dog_search.py and real_dog_vla.py: monotonic() is simulated
               time, sleep(dt) advances the world by dt (in 0.02 s steps) without waiting
  SimDog       the LiveDog interface (odom, send_velocity, stopped, start, stop_move, close). Commands pass the
               clamps of SafeRL config/safety_limits_nav.yaml (vx 0.8 m/s, wz 1.0 rad/s, 1.0 m/s^2, 2.0 rad/s^2)
               and drive building_sim/bsim/robots.py Dog: the fitted Go2 X velocity lags (tau 0.34 s forward,
               0.12 s yaw) and its body (0.70 x 0.31 m) that stops at walls and objects. Odometry is the true pose
               (the real dog's LiDAR odometry drift is not modeled)
  SimLidar     the obstacle-band points the real voxel map gives: a 720-ray scan (0.1 m grid, 8 m) of the floor's
               walls and every object's footprint, from the dog's pose, refreshed every 0.2 s when read
  SimDetector  the Detector interface (latest, wait_after): frames are captured every 0.25 s (the measured OWLv2
               time per frame on basengd), rendered by phase2/p2cam.py at the dog's true pose at that moment, and
               published 0.25 s later with the real OWLv2 (perception/pins.py OwlPinner) result. Only frames that
               the decision code reads are rendered and detected.

Model-server time (SmolVLA subgoal, Qwen3-VL-2B) is charged to the simulated clock as measured by the server.
"""
from __future__ import annotations

import math
import threading
from collections import deque
from multiprocessing.connection import Client

import numpy as np

import p2world as W
from p2world import maps, raycast

FRAME_NS = 250_000_000
STEP_S = 0.02
LIMITS = {"vx": 0.8, "vy": 0.3, "wz": 1.0, "lin_acc": 1.0, "yaw_acc": 2.0}


class SimClock:
    def __init__(self):
        self.t_ns = 1_000_000_000_000
        self.world = None

    def monotonic(self):
        return self.t_ns / 1e9

    def monotonic_ns(self):
        return self.t_ns

    def time(self):
        return self.t_ns / 1e9

    def sleep(self, dt):
        if dt > 0:
            self.world.advance(dt)


class World:
    def __init__(self, scene, clock, render_port=None, seed=0):
        from bsim.robots import Dog
        self.scene, self.clock = scene, clock
        clock.world = self
        self.fl = maps.floor(scene["floor"])
        self.objects = [tuple(o[:4]) for o in scene["objects"]]
        self.occ = W.occ_grid(self.fl, self.objects)
        self.dog = Dog(self.fl, np.array(scene["start"], float), np.random.default_rng(seed))
        self.cmd = np.zeros(3)
        self.target = np.zeros(3)
        self.poses = deque(maxlen=4000)
        self.poses.append((clock.t_ns, *self.dog.x))
        self.render_port = render_port
        self._conn = None
        self.path = [tuple(self.dog.x)]

    def extra_dist(self, px, py):
        return min(float(W.rect_dist(px, py, o)) for o in self.objects) if self.objects else np.inf

    def advance(self, dt):
        end_ns = self.clock.t_ns + int(round(dt * 1e9))
        n = max(1, int(math.ceil(dt / STEP_S - 1e-9)))
        h = dt / n
        for i in range(n):
            tgt = np.array([np.clip(self.target[0], -LIMITS["vx"], LIMITS["vx"]),
                            np.clip(self.target[1], -LIMITS["vy"], LIMITS["vy"]),
                            np.clip(self.target[2], -LIMITS["wz"], LIMITS["wz"])])
            dv = tgt - self.cmd
            lim = np.array([LIMITS["lin_acc"], LIMITS["lin_acc"], LIMITS["yaw_acc"]]) * h
            self.cmd += np.clip(dv, -lim, lim)
            self.dog.cmd = self.cmd.copy()
            self.dog.step(h, self.extra_dist)
            self.clock.t_ns = end_ns if i == n - 1 else self.clock.t_ns + int(round(h * 1e9))
            self.poses.append((self.clock.t_ns, *self.dog.x))
        if math.hypot(*(np.asarray(self.path[-1][:2]) - self.dog.x[:2])) > 0.05:
            self.path.append(tuple(float(v) for v in self.dog.x))

    def pose_at(self, t_ns):
        for p in reversed(self.poses):
            if p[0] <= t_ns:
                return p[1:]
        return self.poses[0][1:]

    def render(self, x, y, yaw):
        for k in range(3):
            try:
                if self._conn is None:
                    self._conn = Client(("127.0.0.1", self.render_port), authkey=b"aeb-vla")
                self._conn.send({"x": float(x), "y": float(y), "yaw": float(yaw),
                                 "objects": [(o[0], o[1], o[2], o[3]) for o in self.objects]})
                r = self._conn.recv()
                if "error" in r:
                    raise RuntimeError("render server: " + r["error"])
                return np.frombuffer(r["image"], np.uint8).reshape(r["h"], r["w"], 3).copy()
            except (OSError, EOFError):
                self._conn = None
                if k == 2:
                    raise


class SimDog:
    def __init__(self, world):
        self.w = world
        self.stopped = False

    def start(self, stand=True):
        return self

    def odom(self):
        x, y, yaw = self.w.dog.x
        return (self.w.clock.t_ns / 1e9, float(x), float(y), float(yaw))

    def send_velocity(self, vx, vy, wz):
        self.w.target = np.array([vx, vy, wz], float)

    def stop_move(self):
        self.w.target = np.zeros(3)
        self.stopped = True

    def close(self):
        pass


def make_lidar(world, base_cls):
    """An instance of real_dog_search.LidarView fed by a simulated scan whenever it is read and older than 0.2 s."""

    class SimLidar(base_cls):
        def __init__(self):
            super().__init__()
            self.last_ns = None

        def refresh(self):
            t = world.clock.t_ns
            if self.last_ns is not None and t - self.last_ns < 200_000_000:
                return
            self.last_ns = t
            x, y, yaw = world.dog.x
            angs = np.linspace(-math.pi, math.pi, 720, endpoint=False)
            rng, _ = raycast(world.fl, np.array([x, y]), angs, 8.0, extra_occ=world.occ)
            m = np.isfinite(rng)
            pts = np.stack([x + rng[m] * np.cos(angs[m]), y + rng[m] * np.sin(angs[m]), np.full(m.sum(), 0.5)], 1)
            base_cls.__call__(self, t / 1e9, pts, (t / 1e9, (float(x), float(y), float(yaw), 0.40)))

        def get(self, max_age_s=1.5):
            self.refresh()
            return super().get(max_age_s)

        def along(self, origin, ang, half_width):
            self.refresh()
            return super().along(origin, ang, half_width)

        def ranges(self, origin, angles, half_bin):
            self.refresh()
            return super().ranges(origin, angles, half_bin)

    return SimLidar()


class SimDetector:
    """The Detector interface on simulated time (see the module docstring)."""

    def __init__(self, world, pinner, phrase, post=None):
        self.w, self.pinner, self.phrase, self.post = world, pinner, phrase, post
        self.t0 = world.clock.t_ns
        self.k, self.res = None, None
        self.halt = threading.Event()
        self.error = None
        self.frames = 0

    def start(self):
        pass

    def _result(self, k):
        if self.k != k:
            t = self.t0 + k * FRAME_NS
            x, y, yaw = self.w.pose_at(t)
            rgb = self.w.render(x, y, yaw)
            boxes, scores, _ = self.pinner.boxes(rgb, self.phrase)
            if self.post is not None:
                boxes, scores = self.post(boxes, scores, rgb.shape[1])
            i = int(np.argmax(scores)) if len(scores) else None
            self.res = {"t_ns": int(t), "box": None if i is None else [float(v) for v in boxes[i]],
                        "score": None if i is None else float(scores[i]), "n": int(len(scores)),
                        "boxes": [[float(v) for v in bb] for bb in boxes], "scores": [float(v) for v in scores],
                        "w": rgb.shape[1], "h": rgb.shape[0], "rgb": rgb, "true_pose": [float(x), float(y), float(yaw)]}
            self.k = k
            self.frames += 1
        return self.res

    @property
    def latest(self):
        k = (self.w.clock.t_ns - self.t0) // FRAME_NS - 1
        return None if k < 0 else self._result(int(k))

    def wait_after(self, t_ns, timeout=4.0):
        k = max(0, (t_ns - self.t0) // FRAME_NS + 1)
        pub = self.t0 + (k + 1) * FRAME_NS
        if self.w.clock.t_ns < pub:
            self.w.clock.sleep((pub - self.w.clock.t_ns) / 1e9)
        return self.latest
