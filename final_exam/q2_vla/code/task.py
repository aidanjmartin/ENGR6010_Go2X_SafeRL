"""Track C task: from the door of a room, find the red chair and stop in front of it, with mid-level actions.

NaVILA-style two levels (Cheng et al., RSS 2025): a high-level policy picks one mid-level action per step from the
dog's front camera image and the instruction; the batch simulation's existing controllers execute it.

  forward   walk 0.75 m ahead (dog_goto: A* on the costmap with lidar obstacles, LQR tracking, lidar SLAM)
  left      turn 30 deg left in place (closed loop on the SLAM heading)
  right     turn 30 deg right in place
  stop      end the episode

The episode succeeds when the dog stops with the gap between its front and the red chair at most 0.65 m (the
mission's success rule in bsim/mission.py). It ends after MAX_STEPS (120) actions.

The expert (for the training data) uses privileged information: the chair's true position, and whether it is in
the camera's view right now. Until the chair has been in view it walks to the room's scan points (bsim's
dog_alone order) and turns a full circle in 30 deg steps at each; once the chair has been in view it walks the A*
path to it and stops when the gap rule holds and the chair is within 25 deg of straight ahead.
"""
from __future__ import annotations

import math

import numpy as np

from bsim import maps
from bsim.control import wrap
from bsim.maps import CFG
from bsim.mission import Mission
from bsim.plan import plan
from bsim.robots import Slam, visible

ACTIONS = ["forward", "left", "right", "stop"]
INSTRUCTION = "Go into the room, find the red chair, and stop in front of it."
MAX_STEPS = 120
STEP_M = 0.75
TURN = math.radians(30)


class RoomTask:
    def __init__(self, floor, room_id, seed):
        self.m = Mission("dog_alone", floor, room_id, seed)
        m = self.m
        fl = maps.floor(floor)
        door = min(m.room["doors"], key=lambda d: 0)         # the first door, as listed
        start = door["outside"]
        d = door["inside"] - door["outside"]
        x0 = np.array([start[0], start[1], math.atan2(d[1], d[0])])
        m.floor_n, m.fl = floor, fl
        m.dog.fl = fl
        m.dog.x = x0.copy()
        m.dog.odom = x0.copy()
        m.dog_est = x0.copy()
        m.slam = Slam(fl, x0.copy(), m.lidar)
        m.obstacles = []
        for _ in range(4):
            m.tick()
        self.t0 = m.t
        self.chair = m.world.target["xy"]
        self.steps = 0
        self.done = False
        self.prev = 3                                         # "stop" as the previous action at the start
        self.seen = False
        self.scan = m._scan_points(m.room, clear=0.6)
        self.si = 0
        self.turns = 0

    # ------------------------------------------------------------------ geometry
    def gap(self):
        d = float(np.linalg.norm(self.m.dog.x[:2] - self.chair))
        return d - CFG["perception"]["chair_radius_m"] - 0.35

    def success(self):
        return self.gap() <= CFG["dog"]["success_distance_m"] + 0.15

    def chair_in_view(self):
        d = self.m.dog
        vis, dist = visible(self.m.fl, d.x[:2], d.x[2], CFG["dog"]["camera"]["hfov_deg"], self.chair, 8.0)
        return vis

    # ------------------------------------------------------------------ execution
    def execute(self, a):
        m = self.m
        self.steps += 1
        self.prev = a
        if ACTIONS[a] == "stop":
            self.done = True
            return
        if ACTIONS[a] == "forward":
            p, yaw = m.dog_est[:2], m.dog_est[2]
            u = np.array([math.cos(yaw), math.sin(yaw)])
            tgt = None
            for L in (STEP_M, 0.5, 0.3):
                q = p + L * u
                r, c = m.fl.cell(q)
                if m.fl.inside(r, c) and m.fl.dist[r, c] > 0.3 and m.world.chair_clear(m.floor_n, *q) > 0.35:
                    tgt = q
                    break
            if tgt is not None:
                m.dog_goto(tgt, stop_dist=0.0, timeout=12)
            else:
                for _ in range(10):
                    m.tick()
        else:
            sgn = 1.0 if ACTIONS[a] == "left" else -1.0
            target = wrap(m.dog_est[2] + sgn * TURN)
            t_end = m.t + 4.0
            while m.t < t_end:
                e = wrap(target - m.dog_est[2])
                if abs(e) < math.radians(3):
                    break
                m.tick((0.0, float(np.clip(2.0 * e, -CFG["dog"]["wz_max"], CFG["dog"]["wz_max"]))))
            for _ in range(4):
                m.tick()
        if self.steps >= MAX_STEPS:
            self.done = True

    # ------------------------------------------------------------------ expert
    def _toward(self, goal, clear_near=None, stop_near=0.0):
        """forward / left / right along the A* path to goal."""
        m = self.m
        obst = [p for p in m.obstacles if clear_near is None or np.linalg.norm(p - clear_near) > 0.7]
        pts = plan(m.fl, maps.costmap(m.floor_n, "dog").with_obstacles(obst), m.dog_est[:2], goal)
        if pts is None or len(pts) < 2:
            tgt = goal
        else:
            P = np.asarray(pts)
            s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            si = min(0.8, s[-1])
            tgt = np.array([np.interp(si, s, P[:, 0]), np.interp(si, s, P[:, 1])])
        d = tgt - m.dog_est[:2]
        e = wrap(math.atan2(d[1], d[0]) - m.dog_est[2])
        if abs(e) > math.radians(20):
            return 1 if e > 0 else 2
        return 0

    def expert(self):
        m = self.m
        if self.chair_in_view():
            self.seen = True
        if self.seen:
            d = self.chair - m.dog_est[:2]
            brg = wrap(math.atan2(d[1], d[0]) - m.dog_est[2])
            if self.gap() <= CFG["dog"]["success_distance_m"] + 0.05:
                if abs(brg) < math.radians(25):
                    return 3
                return 1 if brg > 0 else 2
            return self._toward(self.chair, clear_near=self.chair)
        while self.si < len(self.scan):
            sp = self.scan[self.si]
            if np.linalg.norm(m.dog_est[:2] - sp) > 0.6:
                return self._toward(sp)
            if self.turns < 12:
                self.turns += 1
                return 1
            self.si += 1
            self.turns = 0
        return 3
