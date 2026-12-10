"""Phase 2 chair search on the Go2 X: deterministic, probabilistic (belief) and learned (hybrid) methods, one
decision code for the real dog and for simulation (--dog sim, phase2/simdog.py, run by phase2/sim_batch.py).

Copied from ENGR6010_Go2X_SafeRL_final_exam/final_exam/q2_vla/real_dog_search.py (Dec 8 real runs). Phase 2 adds
--instruction (the full text; the object phrase between "Find the" and "and stop" is the OWLv2 query of the
deterministic and probabilistic methods, so "a blue chair next to the red toolbox" goes to OWLv2 whole), --level and
--trial (kept in header.json), a limit on mid-level decisions (--max-decisions, default 60; with --t-max 240 s),
and the learned method:

learned        the Nov 30 hybrid study's learned subgoals (building_sim/results/hybrid): the fine-tuned SmolVLA
               subgoal model (checkpoint 004000, camera image plus map-memory image, grounded variant) proposes
               the next viewpoint; the memory image comes from the dog's own LiDAR and odometry (phase2/p2learned.py).
               OWLv2 with the noun phrase only ("a blue chair") proposes chair candidates, also while walking;
               two detections in a row confirm one; for an instruction with a relation (L2, L3) Qwen3-VL-2B answers
               yes or no on the confirmed candidate's frame ("Is this the blue chair next to the red toolbox?",
               greedy decoding); a "no" rejects the candidate (its position is kept and drawn red in the memory)
               and the search continues. When the model makes no coverage progress for 4 decisions, or proposes
               nothing new, the coverage order of the same memory chooses the viewpoints (as in the Nov 30 stack).
               The models run in phase2/hserver_p2.py (a copy of building_sim/vla/hserver.py with one more
               request type) on --model-port.

A mid-level decision is one motion primitive: a 30 degree turn, a turn to a heading, one walk to a point, or one
closed-loop approach to a chair. The run ends after --max-decisions of them or --t-max seconds.

Same task, start and safety as real_dog_vla.py: the dog starts outside the search area facing in and must stop with
its front at most 0.65 m from the target chair. Every method uses the OWLv2 detector the team stack uses on real
cameras (perception/pins.py OwlPinner, with its contrast queries for the other chair colors), run on the newest
front-camera frame in a background thread (about 0.25 s per frame on basengd's GPU).

deterministic  the batch simulation's dog_alone pattern without a room map: look straight in from the door; then at
               each scan point along the start heading (--scan-m, distances from the start) turn a full circle in 30
               degree steps and look after each step. Two detections in a row on fresh frames pin the chair. The
               final approach steers on the box's image column and stops on the LiDAR range along its bearing.
probabilistic  track A3 (building_sim/bsim/belief.py) on the real dog: a probability map over the room (a box in
               front of the start, --room-*) holds P(red chair is here). Each look updates it with the measured
               OWLv2 sensor model (results/perception/sensor_model.yaml: detection rate by distance, ray noise,
               pixel noise) and the belief constants of building_sim/config.yaml (clutter density, miss cap, pin
               radius and threshold). A detection's bearing comes from the box column and the camera's horizontal
               field of view (--hfov); its range from the LiDAR points along that bearing, else from the box height.
               The next viewpoint is the one with the highest expected detection probability per second of travel
               and turning; at each, a full turn. A pin needs 0.9 of the mass within 0.6 m; the approach walks to
               1.2 m from the pin, then steers on the box as the deterministic method does.

Motion: real_dog_vla.py's forward and turn code and its LiDAR front clearance (points 0.2 to 0.8 m above the floor
within 0.3 m of the center line). Walking is 0.3 m/s; nothing walks without a fresh LiDAR map; every forward motion
stops when the clearance falls under 0.35 m. The final approach stops at 0.55 m clearance with the chair near the
image center, when the LiDAR along the chair's bearing shows 0.55 m from the body's front (about 0.1 m of coast
follows, from COAST_S); an obstacle under 0.35 m that is not the chair ends the run as blocked, not as a success. Every command passes SafeRL's SafeRobot via LiveDog, and
ANY KEY in the terminal stops the dog.

    cd ~/Go2X_Tello_Team && source .venv/bin/activate
    I="Find the blue chair next to the red toolbox and stop in front of it."
    python phase2/real_dog_search.py --method deterministic --instruction "$I" --level L2 --trial 1 --hfov 74.9 \
        --hardware --dog shadow-ap                                                   # no motion sent
    python phase2/real_dog_search.py --method learned --instruction "$I" --level L2 --trial 1 --hfov 74.9 \
        --room-depth D --room-width W --hardware --dog shadow-ap
    python phase2/real_dog_search.py --method deterministic --instruction "$I" --hfov 74.9 --dog mock \
        --test-video <camera.mp4>                                                    # no robot

Output in <data-dir>/<stamp>_<level>_t<trial>_<method>/: header.json, decisions.jsonl (one line per look, motion,
subgoal, model question and rejected candidate), inputs/step_NNN.jpg (the camera frame, 320 x 240, with the tracked
box), qwen/step_NNN.jpg (learned: the frame Qwen3-VL-2B saw, candidate marked green), memory/step_NNN.png (learned:
the map-memory image the subgoal model saw), record/camera.mp4, summary.json and, for the probabilistic method,
belief/step_NNN.npy. make_run_video.py makes the video.
"""
import argparse
import json
import math
import re
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from multiprocessing.connection import Client
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_dog_vla as rv  # noqa: E402  (puts the team repo on sys.path)
import p2learned as pl  # noqa: E402

METHOD_NAMES = {"deterministic": "deterministic search, OWLv2", "probabilistic": "belief search, OWLv2",
                "learned": "learned subgoals (SmolVLA) and target check (Qwen3-VL-2B), OWLv2"}
SUBGOAL_TASK = "Search the room for the red chair."   # the subgoal model's training text (it searches; Qwen checks)
REJECT_GATE_M = 0.9       # learned: a candidate this close to a rejected one is the same object
PATIENCE = 4              # learned: decisions without coverage progress before the coverage order takes over
MOTION = ("left", "right", "turn", "forward")


def object_phrase(instruction):
    """'Find the blue chair next to the red toolbox and stop in front of it.' -> 'blue chair next to the red toolbox'"""
    m = re.search(r"find the (.+?) and stop", instruction, re.I)
    if not m:
        raise SystemExit(f"--instruction must read 'Find the <object> and stop in front of it.': {instruction!r}")
    return m.group(1).strip()


def noun_phrase(phrase):
    """The object without its relation: 'blue chair next to the red toolbox' -> 'blue chair'."""
    return re.split(r"\s+(?:next to|near|beside|by|behind|in front of|left of|right of)\s+", phrase)[0].strip()
STOP_GAP_M = 0.55          # approach ends at this LiDAR clearance (plus ~0.1 m coast: about 0.45 m, under 0.65)
CENTER_E = 0.25            # |box offset| / half width counted as "straight ahead"
TURN_E = 0.6               # beyond this offset the approach turns 30 degrees in place first
STEER_GAIN, STEER_MAX = 0.8, 0.5
TRACK_SHRINK = 0.6         # nor by a box shorter than this fraction of the last one (an approached chair only grows)
TRACK_GATE_DEG = 15.0      # a locked chair is followed only by boxes within this of its last bearing in the room
LOST_S = 1.5               # approach without a detection this long: search again
APPROACH_MAX_S, APPROACH_MAX_M = 40.0, 6.0
CAM_AHEAD_M = 0.30         # camera ahead of the body center (building_sim/vla/gzcam.py, the simulated camera)
CHAIR_HALF_WIDTH_M = 0.20  # LiDAR points this close to the chair's bearing ray count as the chair
CHAIR_HALF_DEPTH_M = 0.25  # SafeRL config/tags.yaml owl.half_depth_m chair: box bottom/LiDAR front to chair center
MAX_RANGE_M = 11.0         # Phase 2: results/perception/sensor_model.yaml max_range_m; a box whose height puts the
                           # chair farther is dropped (Dec 8 run 202122Z and a simulation test locked onto such boxes)

CHECKLIST = [
    "The props are placed for this level's layout (PHASE2_RUNBOOK.md); the dog stands on the start mark, facing "
    "into the search area, and has not been carried since its LiDAR map started.",
    "Someone stands near the dog with the Go2 handheld remote the whole run.",
    "ANY KEY in this terminal stops the dog (zero velocity, then StopMove). Press a key before driving with the "
    "remote: over the hotspot the PC cannot see the remote's sticks.",
    "Walking is at most 0.3 m/s and stops under 0.35 m LiDAR clearance; turns are 30 degree steps in place; the run "
    "ends after --t-max seconds or --max-decisions motions.",
    "The PC's dog interface is joined to the dog's hotspot (and, for --method learned, the model server is up).",
]


class EndRun(Exception):
    pass


# ---------------------------------------------------------------------------------------------------- perception
def gate_boxes(boxes, scores, w, hfov_deg, obj_h):
    """Drop boxes whose height puts the object beyond MAX_RANGE_M (f * object height / box height)."""
    f = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
    keep = [i for i, b in enumerate(boxes) if b[3] - b[1] > 0 and f * obj_h / (b[3] - b[1]) <= MAX_RANGE_M]
    return np.asarray(boxes, float).reshape(-1, 4)[keep], np.asarray(scores, float)[keep]


class Detector(threading.Thread):
    """OWLv2 on the newest frame, continuously. latest: dict(t_ns, box, score, w, h, rgb) or None before the first."""

    def __init__(self, tap, phrase, contrast=None, hfov=74.9):
        super().__init__(daemon=True)
        self.phrase = phrase
        from perception.pins import OwlPinner
        self.pinner = OwlPinner()
        if contrast:
            self.pinner.pc["owl"]["contrast_colors"]["chair"] = list(contrast)
        self.tap = tap
        self.hfov = hfov
        self.obj_h = load_sensor()[2]
        self.cond = threading.Condition()
        self.latest = None
        self.halt = threading.Event()
        self.error = None

    def run(self):
        last = None
        try:
            while not self.halt.is_set():
                t_ns, rgb = self.tap.get()
                if t_ns is None or t_ns == last:
                    time.sleep(0.01)
                    continue
                last = t_ns
                boxes, scores, _ = self.pinner.boxes(rgb, self.phrase)
                boxes, scores = gate_boxes(boxes, scores, rgb.shape[1], self.hfov, self.obj_h)
                i = int(np.argmax(scores)) if len(scores) else None
                res = {"t_ns": int(t_ns), "box": None if i is None else [float(v) for v in boxes[i]],
                       "score": None if i is None else float(scores[i]), "n": int(len(scores)),
                       "boxes": [[float(v) for v in bb] for bb in boxes], "scores": [float(v) for v in scores],
                       "w": rgb.shape[1], "h": rgb.shape[0], "rgb": rgb}
                with self.cond:
                    self.latest = res
                    self.cond.notify_all()
        except Exception as e:      # surfaced by wait_after
            self.error = e

    def wait_after(self, t_ns, timeout=4.0):
        t_end = time.monotonic() + timeout
        with self.cond:
            while self.latest is None or self.latest["t_ns"] <= t_ns:
                if self.error is not None:
                    raise self.error
                left = t_end - time.monotonic()
                if left <= 0:
                    raise RuntimeError(f"no detector result on a fresh frame for {timeout} s")
                self.cond.wait(left)
            return self.latest


def offset_e(det):
    """Box center column relative to the image center, in half widths: positive = chair to the right."""
    b = det["box"]
    return (0.5 * (b[0] + b[2]) - det["w"] / 2) / (det["w"] / 2)


class LidarView(rv.FrontClearance):
    """FrontClearance plus the obstacle-band points themselves (odometry frame), for ranges along a bearing."""

    def __init__(self):
        super().__init__()
        self.pts = None
        self.raw, self.raw_pose = None, None

    def __call__(self, t, pts, latest_pose):
        super().__call__(t, pts, latest_pose)
        if latest_pose is None:
            return
        z = latest_pose[1][3]
        p = np.asarray(pts, float)
        self.raw, self.raw_pose = p.copy(), [float(v) for v in latest_pose[1][:4]]
        floor = z - rv.BODY_HEIGHT_M
        p = p[(p[:, 2] > floor + rv.BAND[0]) & (p[:, 2] < floor + rv.BAND[1])]
        self.pts = p[:, :2].copy()

    def along(self, origin, ang, half_width):
        """Nearest band point ahead along a ray: min distance along it of points within half_width of the ray."""
        if self.pts is None or self.get() is None:
            return np.inf
        d = self.pts - origin
        c, s = math.cos(ang), math.sin(ang)
        al, perp = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
        m = (al > 0.3) & (np.abs(perp) < half_width)
        return float(al[m].min()) if m.any() else np.inf

    def ranges(self, origin, angles, half_bin):
        """Nearest band point within half_bin of each world angle, farther than 0.3 m (inf when none)."""
        out = np.full(len(angles), np.inf)
        if self.pts is None or self.get() is None:
            return out
        d = self.pts - origin
        r = np.hypot(d[:, 0], d[:, 1])
        a = np.arctan2(d[:, 1], d[:, 0])
        m = r > 0.3
        r, a = r[m], a[m]
        for k, ang in enumerate(angles):
            sel = np.abs(rv.wrap(a - ang)) < half_bin
            if sel.any():
                out[k] = r[sel].min()
        return out


# ---------------------------------------------------------------------------------------------------- belief
def load_sensor():
    import yaml
    team = rv.TEAM
    sm = yaml.safe_load(open(team / "results/perception/sensor_model.yaml"))
    bc = yaml.safe_load(open(team / "building_sim/config.yaml"))["perception"]["belief"]
    ph = yaml.safe_load(open(team / "config/perception.yaml"))["owl"]["object_height_m"]["chair"]
    return sm, bc, ph


class RoomBelief:
    """building_sim/bsim/belief.py Belief on a box-shaped room in front of the start pose (no floor plan)."""

    def __init__(self, start, depth, width, door_m, lateral_m, hfov_deg):
        self.sm, self.bc, self.chair_h = load_sensor()
        self.table = np.array(self.sm["p_table"], float)
        self.rmax = float(self.sm["max_range_m"])
        self.hf = math.radians(hfov_deg)
        x0, y0, yaw0 = start
        self.start = start
        c, s = math.cos(yaw0), math.sin(yaw0)
        self.to_world = lambda u, v: np.stack([x0 + c * u - s * v, y0 + s * u + c * v], -1)
        cl, st = float(self.bc["min_clear_m"]), 0.1 * float(self.bc["stride"])
        us = np.arange(door_m + cl, door_m + depth - cl + 1e-9, st)
        vs = np.arange(lateral_m - width / 2 + cl, lateral_m + width / 2 - cl + 1e-9, st)
        U, V = np.meshgrid(us, vs)
        self.P = self.to_world(U.ravel(), V.ravel())
        self.N = len(self.P)
        self.b = np.full(self.N, 1.0 / self.N)
        vc = 0.6
        vu = np.arange(door_m + vc, door_m + depth - vc + 1e-9, float(self.bc["view_spacing_m"]))
        vv = np.arange(lateral_m - width / 2 + vc, lateral_m + width / 2 - vc + 1e-9, float(self.bc["view_spacing_m"]))
        if not len(vu):
            vu = np.array([door_m + depth / 2])
        if not len(vv):
            vv = np.array([lateral_m])
        VU, VV = np.meshgrid(vu, vv)
        self.V = self.to_world(VU.ravel(), VV.ravel())
        self.visited = []

    def p_detect(self, d):
        t = self.table
        d = np.asarray(d, float)
        p = np.interp(d, t[:, 0], t[:, 1])
        p = np.where(d < t[0, 0], t[0, 1] * np.clip(d / t[0, 0], 0, None), p)
        return np.where(d > self.rmax, 0.0, p)

    def frame(self, cam_xy, cam_yaw, det, lidar):
        """One look. det: the detector result (box or None). Returns the detection's world point or None."""
        bc, hf = self.bc, self.hf
        D = self.P - cam_xy
        dist = np.hypot(D[:, 0], D[:, 1])
        brg = rv.wrap(np.arctan2(D[:, 1], D[:, 0]) - cam_yaw)
        infov = (np.abs(brg) < hf / 2) & (dist < self.rmax) & (dist > 0.05)
        nr = 48
        angs = cam_yaw + np.linspace(-hf / 2, hf / 2, nr)
        rng = lidar.ranges(cam_xy, angs, hf / nr / 2) if lidar is not None else np.full(nr, np.inf)
        k = np.clip(np.rint((brg + hf / 2) / hf * (nr - 1)).astype(int), 0, nr - 1)
        vis = infov & (dist < rng[k] + 2 * CHAIR_HALF_DEPTH_M + 0.1)   # the chair's own LiDAR points do not hide it
        pd = self.p_detect(dist) * vis
        L = 1.0 - np.minimum(pd, bc["p_miss_cap"])
        z = None
        if det is not None and det["box"] is not None:
            w = det["w"]
            f = (w / 2) / math.tan(hf / 2)
            b = det["box"]
            ray = cam_yaw - math.atan((0.5 * (b[0] + b[2]) - w / 2) / f)      # positive bearing = left
            r_l = lidar.ranges(cam_xy, [ray], math.radians(3.0))[0] if lidar is not None else np.inf
            hpx = b[3] - b[1]
            if np.isfinite(r_l):
                r, src = r_l + CHAIR_HALF_DEPTH_M, "lidar"
            elif hpx > 4:
                r, src = f * self.chair_h / hpx, "box height"
            else:
                r, src = None, None
            if r is not None:
                z = cam_xy + r * np.array([math.cos(ray), math.sin(ray)])
                sa = float(self.sm["ray_sigma_frac"]) * r + float(bc["pos_sigma_m"])
                sc = r * float(self.sm["pixel_sigma"]) / f + float(bc["pos_sigma_m"])
                e = self.P - z
                ca, sn = math.cos(ray), math.sin(ray)
                along, across = e[:, 0] * ca + e[:, 1] * sn, -e[:, 0] * sn + e[:, 1] * ca
                g = np.exp(-0.5 * (along ** 2 / sa ** 2 + across ** 2 / sc ** 2)) / (2 * math.pi * sa * sc)
                L = L + pd * g / float(bc["clutter_density"])
                z = (z, src, r)
        self.b *= L
        s = self.b.sum()
        if s <= 0 or not np.isfinite(s):
            self.b[:] = 1.0 / self.N
        else:
            self.b /= s
        np.maximum(self.b, 1e-12, out=self.b)
        self.b /= self.b.sum()
        return z

    def best(self):
        r = float(self.bc["pin_radius_m"])
        i = int(np.argmax(self.b))
        m = np.linalg.norm(self.P - self.P[i], axis=1) < r
        w = self.b[m]
        return float(w.sum()), (self.P[m] * w[:, None]).sum(0) / w.sum()

    def next_view(self, here, spin_s):
        """Viewpoint with the highest expected detection probability of a full turn per second, as Belief.view_table
        (omnidirectional, no occlusion: the room has no floor plan)."""
        n = max(1.0, math.degrees(self.hf) / 30.0)            # looks per cell in view during a 12-look turn
        dist = np.linalg.norm(self.V[:, None, :] - self.P[None, :, :], axis=2)
        PD = self.p_detect(dist)
        pdet = (self.b[None, :] * (1 - (1 - np.minimum(PD, self.bc["p_miss_cap"])) ** n)).sum(1)
        travel = 1.3 * np.linalg.norm(self.V - here, axis=1) / rv.FWD_SPEED
        util = pdet / (travel + spin_s)
        for v in self.visited:
            util[np.linalg.norm(self.V - v, axis=1) < 0.9] = -1
        j = int(np.argmax(util))
        if util[j] <= 0 or pdet[j] < float(self.bc["min_pdet"]):
            return None, float(pdet[j])
        return self.V[j], float(pdet[j])


# ---------------------------------------------------------------------------------------------------- the run
class Run:
    def __init__(self, a, dog, lidar, det, out, t0):
        self.a, self.dog, self.lidar, self.det, self.out, self.t0 = a, dog, lidar, det, out, t0
        self.log = open(out / "decisions.jsonl", "w")
        self.n = 0
        self.motion_end_ns = time.monotonic_ns()
        self.belief = None
        self.target_brg = None                  # the locked chair's bearing in the odometry frame
        self.target_h = None                    # and its last box height, pixels
        self.yaw_hist = deque(maxlen=400)       # (t_ns, yaw), to place a frame's boxes at the yaw it was taken at
        self.chair_h = load_sensor()[2]
        self.decisions = 0                      # mid-level decisions (motion primitives), limit --max-decisions
        self.mem = None                         # learned: the LiDAR memory
        self.rejected = []                      # learned: world positions of rejected candidates
        self.model = None                       # learned: connection to the model server
        self.sim = None                         # simulation: the simdog World (charges model time to its clock)
        self.stats = {"qwen": [], "subgoals": 0, "fallback_subgoals": 0, "model_s": 0.0, "rejected": 0}

    # --- bookkeeping
    def check(self):
        if self.dog.stopped:
            raise EndRun("stopped by the safety layer or a key")
        if time.monotonic() - self.t0 > self.a.t_max:
            raise EndRun("time limit")
        if self.decisions >= self.a.max_decisions:
            raise EndRun("decision limit")

    def clearance(self):
        if self.lidar is None:
            return float("inf")      # mock dog only
        return self.lidar.get()

    def save_input(self, d):
        rgb = d["rgb"]
        h, w = rgb.shape[:2]
        s = min(320 / w, 240 / h)
        small = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        img = np.zeros((240, 320, 3), np.uint8)
        y0, x0 = (240 - small.shape[0]) // 2, (320 - small.shape[1]) // 2
        img[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
        if d["box"] is not None:
            b = [int(round(v * s)) for v in d["box"]]
            cv2.rectangle(img, (x0 + b[0], y0 + b[1]), (x0 + b[2], y0 + b[3]), (255, 40, 40), 2)
        cv2.imwrite(str(self.out / "inputs" / f"step_{self.n:03d}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    def record(self, phase, action, d=None, **kw):
        pose = rv.wait_pose(self.dog)
        rec = {"step": self.n, "t_s": round(time.monotonic() - self.t0, 2), "t_mono_ns": time.monotonic_ns(),
               "phase": phase, "action": action, "pose_odom": [round(float(v), 3) for v in pose],
               "clearance_m": self.clearance()}
        if d is not None:
            rec.update({"frame_t_mono_ns": d["t_ns"], "frame_age_s": round((time.monotonic_ns() - d["t_ns"]) / 1e9, 3),
                        "box": None if d["box"] is None else [round(v, 1) for v in d["box"]],
                        "score": None if d["score"] is None else round(d["score"], 3),
                        "offset": None if d["box"] is None else round(offset_e(d), 3)})
            self.save_input(d)
        if self.belief is not None:
            m, xy = self.belief.best()
            rec["belief_best_mass"], rec["belief_best_xy"] = round(m, 3), [round(float(v), 2) for v in xy]
            np.save(self.out / "belief" / f"step_{self.n:03d}.npy", self.belief.b.astype(np.float32))
        rec.update(kw)
        if action in MOTION and rec.get("result") != "skip":
            self.decisions += 1
        rec["decisions"] = self.decisions
        rec["note"] = self.note(rec)
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        if not getattr(self.a, "quiet", False):
            print({k: v for k, v in rec.items() if k not in ("t_mono_ns", "frame_t_mono_ns")}, flush=True)
        self.n += 1
        return rec

    @staticmethod
    def note(r):
        s = "target %.2f" % r["score"] if r.get("score") is not None else "no target"
        if r.get("belief_best_mass") is not None:
            s += ", belief %.2f" % r["belief_best_mass"]
        c = r.get("clearance_m")
        if c is not None and np.isfinite(c):
            s += ", clearance %.2f m" % c
        return s

    # --- motion
    def turn_by(self, ang):
        """In-place turn of ang radians (real_dog_vla.turn with any angle)."""
        dog = self.dog
        if abs(ang) < math.radians(10):
            return "skip", 0.0
        _, _, yaw0 = rv.wait_pose(dog)
        t_end = time.monotonic() + abs(ang) / 0.8 + 2.0
        reason, prev = "timeout", (time.monotonic(), 0.0)
        while time.monotonic() < t_end and not dog.stopped:
            _, _, yaw = rv.wait_pose(dog)
            turned, now = abs(rv.wrap(yaw - yaw0)), time.monotonic()
            rate = max(0.0, (turned - prev[1]) / max(now - prev[0], 1e-3))
            prev = (now, turned)
            if turned + rate * rv.COAST_S >= abs(ang):
                reason = "done"
                break
            dog.send_velocity(0.0, 0.0, math.copysign(rv.TURN_RATE, ang))
            time.sleep(0.05)
        rv.settle(dog)
        _, _, yaw = rv.wait_pose(dog)
        self.motion_end_ns = time.monotonic_ns()
        return reason, math.degrees(rv.wrap(yaw - yaw0))

    def turn30(self, sign):
        r, deg = rv.turn(self.dog, sign)
        self.motion_end_ns = time.monotonic_ns()
        return r, deg

    def goto(self, xy, phase, watch=None):
        """Turn to face xy, then walk to it with heading hold on the target; stops under 0.35 m clearance.
        watch(detector result) -> True stops the walk early (learned method: a new chair candidate); result 'seen'."""
        dog = self.dog
        x, y, yaw = rv.wait_pose(dog)
        d = math.hypot(xy[0] - x, xy[1] - y)
        if d < 0.25:
            return "there", 0.0
        r, deg = self.turn_by(rv.wrap(math.atan2(xy[1] - y, xy[0] - x) - yaw))
        self.record(phase, "turn", result=r, turned_deg=round(deg, 1))
        self.check()
        if self.clearance() is None:
            self.record(phase, "wait", result="no fresh LiDAR, no step")
            return "no lidar", 0.0
        x0, y0, _ = rv.wait_pose(dog)
        t_end = time.monotonic() + d / rv.FWD_SPEED + 4.0
        reason, prev = "timeout", (time.monotonic(), 0.0)
        while time.monotonic() < t_end and not dog.stopped:
            x, y, yaw = rv.wait_pose(dog)
            rem, moved, now = math.hypot(xy[0] - x, xy[1] - y), math.hypot(x - x0, y - y0), time.monotonic()
            speed = max(0.0, (moved - prev[1]) / max(now - prev[0], 1e-3))
            prev = (now, moved)
            if rem <= speed * rv.COAST_S + 0.05 or moved + speed * rv.COAST_S >= d:
                reason = "done"
                break
            c = self.clearance()
            if c is None:
                reason = "LiDAR stale"
                break
            if c < rv.MARGIN_M:
                reason = "obstacle"
                break
            if watch is not None:
                raw = self.det.latest
                if raw is not None and raw["t_ns"] > self.motion_end_ns:
                    self.motion_end_ns = raw["t_ns"]
                    if watch(raw):
                        reason = "seen"
                        break
            want = math.atan2(xy[1] - y, xy[0] - x)
            dog.send_velocity(rv.FWD_SPEED, 0.0, float(np.clip(1.5 * rv.wrap(want - yaw), -0.5, 0.5)))
            time.sleep(0.05)
        rv.settle(dog)
        x, y, _ = rv.wait_pose(dog)
        self.motion_end_ns = time.monotonic_ns()
        moved = math.hypot(x - x0, y - y0)
        self.record(phase, "forward", result=reason, moved_m=round(moved, 2))
        return reason, moved

    # --- candidates (learned method)
    def box_xy(self, d, b):
        """World position of a box's object: bearing from its column, range from the LiDAR along that bearing (plus
        the chair's half depth) when that agrees with the box height, else from the box height."""
        x, y, _ = rv.wait_pose(self.dog)
        yaw = self.yaw_at(d["t_ns"])
        cam = np.array([x + CAM_AHEAD_M * math.cos(yaw), y + CAM_AHEAD_M * math.sin(yaw)])
        f = (d["w"] / 2) / math.tan(math.radians(self.a.hfov) / 2)
        ray = yaw - math.atan((0.5 * (b[0] + b[2]) - d["w"] / 2) / f)
        hpx = max(b[3] - b[1], 1.0)
        r_box = f * self.chair_h / hpx
        r_l = self.lidar.ranges(cam, [ray], math.radians(3.0))[0] if self.lidar is not None else np.inf
        r = r_l + CHAIR_HALF_DEPTH_M if np.isfinite(r_l) and abs(r_l - r_box) < 0.5 * r_box + 0.5 else r_box
        return cam + r * np.array([math.cos(ray), math.sin(ray)])

    def is_rejected(self, xy):
        return any(np.linalg.norm(xy - r) < REJECT_GATE_M for r in self.rejected)

    # --- tracking
    def yaw_at(self, t_ns):
        _, _, yaw = rv.wait_pose(self.dog)
        self.yaw_hist.append((time.monotonic_ns(), yaw))
        best = min(self.yaw_hist, key=lambda h: abs(h[0] - t_ns))
        return best[1] if abs(best[0] - t_ns) < 2e8 else yaw

    def track(self, d):
        """The detector result reduced to the locked chair: the box nearest the locked bearing within
        TRACK_GATE_DEG (box None when there is none); with no lock yet, the best-scoring box, which becomes the lock."""
        if d is None:
            return d
        if not d["boxes"]:
            return dict(d, box=None, score=None)
        yaw = self.yaw_at(d["t_ns"])
        f = (d["w"] / 2) / math.tan(math.radians(self.a.hfov) / 2)
        brgs = [yaw - math.atan((0.5 * (b[0] + b[2]) - d["w"] / 2) / f) for b in d["boxes"]]
        hs = [b[3] - b[1] for b in d["boxes"]]
        if self.target_brg is None:
            ok = [k for k, b in enumerate(d["boxes"]) if not (self.rejected and self.is_rejected(self.box_xy(d, b)))]
            if not ok:
                return dict(d, box=None, score=None)
            i = max(ok, key=lambda k: d["scores"][k])
        else:
            errs = [abs(rv.wrap(b - self.target_brg)) if (self.target_h is None or h >= TRACK_SHRINK * self.target_h)
                    else np.inf for b, h in zip(brgs, hs)]
            i = int(np.argmin(errs))
            if errs[i] > math.radians(TRACK_GATE_DEG):
                return dict(d, box=None, score=None)
        self.target_brg, self.target_h = brgs[i], hs[i]
        return dict(d, box=d["boxes"][i], score=d["scores"][i])

    # --- looking
    def look(self, phase, action="look", lock=False):
        self.check()
        d = self.det.wait_after(self.motion_end_ns)
        if lock:
            d = self.track(d)
        self.motion_end_ns = max(self.motion_end_ns, d["t_ns"])     # the next look needs a newer frame
        if self.mem is not None:
            self.mem_frame(d)
        z = None
        if self.belief is not None:
            x, y, yaw = rv.wait_pose(self.dog)
            cam = np.array([x + CAM_AHEAD_M * math.cos(yaw), y + CAM_AHEAD_M * math.sin(yaw)])
            z = self.belief.frame(cam, yaw, d, self.lidar)
        extra = {}
        if z is not None:
            extra = {"det_xy": [round(float(v), 2) for v in z[0]], "det_range_src": z[1], "det_range_m": round(z[2], 2)}
        self.record(phase, action, d, **extra)
        return d

    def confirmed(self, phase):
        """Two-detection pin: a detection, then another on the next fresh frame without moving."""
        self.target_brg = self.target_h = None
        d = self.look(phase, lock=True)
        if d["box"] is None:
            return None
        d2 = self.look(phase, "confirm", lock=True)          # the same chair (within the gate), not any chair
        return d2 if d2["box"] is not None else None

    def spin(self, phase, stop_on=None):
        """Full turn in 12 steps of 30 degrees, a look before each. stop_on(det) -> True ends the turn early."""
        t = time.monotonic()
        for k in range(12):
            d = self.look(phase)
            if stop_on is not None and stop_on(d):
                return d, time.monotonic() - t
            if k < 11:
                r, deg = self.turn30(1.0)
                self.record(phase, "left", result=r, turned_deg=round(deg, 1))
        r, deg = self.turn30(1.0)
        self.record(phase, "left", result=r, turned_deg=round(deg, 1))
        return None, time.monotonic() - t

    def chair_gap(self, d):
        """Gap from the body's front to the nearest LiDAR point along the chair's bearing (box column, --hfov),
        or inf when that point is much nearer than the box height says the chair is (then it is something else,
        e.g. a door leaf beside the path). Box range as perception/pins.py: f * object height / box height."""
        if self.lidar is None:
            return float("inf")
        x, y, yaw = rv.wait_pose(self.dog)
        w, h, b = d["w"], d["h"], d["box"]
        f = (w / 2) / math.tan(math.radians(self.a.hfov) / 2)
        brg = yaw - math.atan((0.5 * (b[0] + b[2]) - w / 2) / f)
        r_body = self.lidar.along(np.array([x, y]), brg, CHAIR_HALF_WIDTH_M)
        clipped = b[1] <= 2 or b[3] >= h - 2
        if np.isfinite(r_body) and not clipped and b[3] - b[1] > 4:
            r_box = f * self.chair_h / (b[3] - b[1])
            if r_body - CAM_AHEAD_M < 0.5 * r_box - 0.2:
                return float("inf")
        return r_body - rv.BODY_FRONT_M

    # --- the final approach (both methods)
    def approach(self, target_xy=None):
        """Steer on the box column toward the chair; stop at STOP_GAP_M clearance with the chair ahead.
        Returns 'arrived', 'lost' or 'limit'. With target_xy (belief pin) and no detection, steer to the pin."""
        dog = self.dog
        self.check()
        self.decisions += 1                     # the closed-loop approach is one mid-level decision
        x0, y0, _ = rv.wait_pose(dog)
        t_start, last_seen, last_rec = time.monotonic(), time.monotonic(), 0
        seen_t = self.motion_end_ns
        good = None
        while True:
            self.check()
            x, y, yaw = rv.wait_pose(dog)
            if time.monotonic() - t_start > APPROACH_MAX_S or math.hypot(x - x0, y - y0) > APPROACH_MAX_M:
                rv.settle(dog)
                self.record("approach", "stop", result="approach limit")
                return "limit"
            self.yaw_hist.append((time.monotonic_ns(), yaw))
            raw = self.det.latest
            fresh = raw is not None and raw["t_ns"] > seen_t
            if fresh:
                seen_t = raw["t_ns"]
                cur = self.track(raw)
                if cur["box"] is not None:
                    good, last_seen = cur, time.monotonic()
            d = good
            c = self.clearance()
            have = d is not None and d["box"] is not None and time.monotonic() - last_seen < LOST_S
            if c is None:
                dog.send_velocity(0.0, 0.0, 0.0)
                time.sleep(0.05)
                continue
            if have:
                e = offset_e(d)
                g = self.chair_gap(d)
                if g <= STOP_GAP_M and abs(e) < 2 * CENTER_E:
                    rv.settle(dog)
                    self.motion_end_ns = time.monotonic_ns()
                    d2 = self.track(self.det.wait_after(self.motion_end_ns))
                    d = d2 if d2["box"] is not None else d
                    self.record("approach", "stop", d, result="at the chair", chair_gap_m=round(self.chair_gap(d), 2))
                    return "arrived"
                if abs(e) > TURN_E:
                    dog.send_velocity(0.0, 0.0, 0.0)
                    r, deg = self.turn30(-1.0 if e > 0 else 1.0)
                    self.record("approach", "right" if e > 0 else "left", d, result=r, turned_deg=round(deg, 1))
                    seen_t, last_seen = self.motion_end_ns, time.monotonic()
                    good = None              # Phase 2 fix: wait for a frame taken after the turn (the Dec 8 code
                    continue                 # reused the old box and turned again, and again)
                if c < rv.MARGIN_M:
                    rv.settle(dog)
                    if abs(e) < CENTER_E and g <= c + 0.15:      # the obstacle straight ahead is the chair
                        self.record("approach", "stop", d, result="at the chair (safety margin)", chair_gap_m=round(g, 2))
                        return "arrived"
                    self.record("approach", "stop", d, result="blocked: obstacle that is not the chair",
                                chair_gap_m=round(g, 2))
                    return "blocked"
                dog.send_velocity(rv.FWD_SPEED, 0.0, float(np.clip(-STEER_GAIN * e, -STEER_MAX, STEER_MAX)))
                if fresh and time.monotonic() - last_rec > 0.5:
                    self.record("approach", "steer", d, result="walking", chair_gap_m=round(g, 2))
                    last_rec = time.monotonic()
            elif target_xy is not None:
                dist = math.hypot(target_xy[0] - x, target_xy[1] - y)
                gap = dist - rv.BODY_FRONT_M - 0.30
                if gap <= 0.45:
                    rv.settle(dog)
                    self.motion_end_ns = time.monotonic_ns()
                    d = self.track(self.det.wait_after(self.motion_end_ns))
                    self.record("approach", "stop", d, result="at the pin")
                    return "arrived"
                if c < rv.MARGIN_M:
                    rv.settle(dog)
                    self.record("approach", "stop", result="blocked: obstacle before the pin")
                    return "blocked"
                want = math.atan2(target_xy[1] - y, target_xy[0] - x)
                err = rv.wrap(want - yaw)
                if abs(err) > math.radians(35):
                    dog.send_velocity(0.0, 0.0, 0.0)
                    r, deg = self.turn_by(err)
                    self.record("approach", "turn", result=r, turned_deg=round(deg, 1))
                    continue
                dog.send_velocity(rv.FWD_SPEED, 0.0, float(np.clip(1.5 * err, -0.5, 0.5)))
            elif time.monotonic() - last_seen < LOST_S:      # no detection yet or a short gap: hold still
                dog.send_velocity(0.0, 0.0, 0.0)
            else:
                rv.settle(dog)
                self.motion_end_ns = time.monotonic_ns()
                self.record("approach", "stop", result="chair lost")
                return "lost"
            time.sleep(0.05)

    # --- methods
    def deterministic(self):
        x0, y0, yaw0 = rv.wait_pose(self.dog)
        pin = self.confirmed("door")
        scan = [float(s) for s in self.a.scan_m.split(",") if s.strip()]
        k = 0
        while True:
            if pin is not None:
                res = self.approach()
                if res == "arrived":
                    return "stopped at the chair"
                if res == "limit":
                    return "approach limit"
                if res == "blocked":
                    return "blocked by an obstacle"
                self.target_brg = self.target_h = None
                pin, _ = self.spin("search", stop_on=lambda d: d["box"] is not None)
                if pin is not None:
                    pin = self.confirmed("search")
                continue
            if k >= len(scan):
                return "not found after the last scan point"
            tgt = (x0 + scan[k] * math.cos(yaw0), y0 + scan[k] * math.sin(yaw0))
            k += 1
            self.goto(tgt, "scan")
            d, _ = self.spin("scan", stop_on=lambda d: d["box"] is not None)
            if d is not None:
                pin = self.confirmed("scan")

    def probabilistic(self):
        a = self.a
        start = rv.wait_pose(self.dog)
        self.belief = RoomBelief(start, a.room_depth, a.room_width, a.room_door_m, a.room_lateral_m, a.hfov)
        np.save(self.out / "belief" / "cells.npy", self.belief.P.astype(np.float32))   # cell positions, odometry frame
        bc = self.belief.bc
        self.look("door")
        self.look("door")
        spin_s, views = 20.0, 0
        while True:
            m, xy = self.belief.best()
            if m >= float(bc["pin_threshold"]):
                break
            x, y, _ = rv.wait_pose(self.dog)
            here = np.array([x, y])
            if views >= int(bc["max_views"]):
                v = None
            else:
                v, pdet = self.belief.next_view(here, spin_s)
            if v is None:
                if m >= float(bc["fallback_threshold"]):
                    break
                return "not found (no viewpoint left)"
            views += 1
            self.record("plan", "viewpoint", result=f"view {views}", view_xy=[round(float(t), 2) for t in v],
                        view_pdet=round(pdet, 3))
            self.goto(v, "travel")
            x, y, _ = rv.wait_pose(self.dog)
            self.belief.visited.append(np.array([x, y]))
            _, spin_s = self.spin("view", stop_on=lambda d: self.belief.best()[0] >= float(bc["pin_threshold"]))
        m, pin = self.belief.best()
        self.record("plan", "pin", result=f"pin mass {m:.2f}", pin_xy=[round(float(t), 2) for t in pin])
        x, y, _ = rv.wait_pose(self.dog)
        dist = math.hypot(pin[0] - x, pin[1] - y)
        if dist > 1.6:
            u = np.array([x, y]) - pin
            self.goto(pin + u / np.linalg.norm(u) * 1.2, "travel")
        x, y, yaw = rv.wait_pose(self.dog)
        r, deg = self.turn_by(rv.wrap(math.atan2(pin[1] - y, pin[0] - x) - yaw))
        self.record("approach", "turn", result=r, turned_deg=round(deg, 1))
        x, y, _ = rv.wait_pose(self.dog)
        self.target_brg = math.atan2(pin[1] - y, pin[0] - x)     # follow the box that lies toward the pin
        self.target_h = None
        res = self.approach(target_xy=pin)
        return {"arrived": "stopped at the chair", "limit": "approach limit", "lost": "chair lost",
                "blocked": "blocked by an obstacle"}[res]

    # --- the learned method
    def ask_model(self, req):
        if self.model is None:
            self.model = Client(("127.0.0.1", self.a.model_port), authkey=b"aeb-vla")
        t = time.perf_counter()
        self.model.send(req)
        r = self.model.recv()
        if r.get("error"):
            raise RuntimeError("model server: " + r["error"])
        s = float(r.get("s", time.perf_counter() - t))
        self.stats["model_s"] += s
        if self.sim is not None:
            self.sim.clock.sleep(s)              # the dog stands still while the model runs
        return r

    def mem_frame(self, d):
        """Coverage update of the memory from one detector frame, at the camera pose of the frame's time."""
        x, y, _ = rv.wait_pose(self.dog)
        yaw = self.yaw_at(d["t_ns"])
        cam = np.array([x + CAM_AHEAD_M * math.cos(yaw), y + CAM_AHEAD_M * math.sin(yaw)])
        self.mem.frame(cam, yaw, self.a.hfov, self.lidar)

    def new_candidate(self, d):
        return any(not self.is_rejected(self.box_xy(d, b)) for b in d["boxes"])

    def watch(self, d):
        self.mem_frame(d)
        return self.new_candidate(d)

    def ask_qwen(self, d):
        """Yes or no from Qwen3-VL-2B on the candidate's frame (640 px wide, the candidate's box drawn green)."""
        rgb = d["rgb"]
        h, w = rgb.shape[:2]
        s = 640 / w
        img = np.ascontiguousarray(cv2.resize(rgb, (640, int(round(h * s))), interpolation=cv2.INTER_AREA))
        b = [int(round(v * s)) for v in d["box"]]
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 255, 0), 3)
        q = f"Look at the chair inside the green rectangle. Is this the {self.a.phrase}? Answer yes or no."
        r = self.ask_model({"op": "ask_image", "image": img.tobytes(), "h": img.shape[0], "w": img.shape[1],
                            "text": q, "n": 4})
        yes = r["text"].strip().lower().startswith("yes")
        cv2.imwrite(str(self.out / "qwen" / f"step_{self.n:03d}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        self.stats["qwen"].append(int(yes))
        self.record("check", "ask", d, question=q, answer=r["text"], yes=yes, model_s=round(float(r["s"]), 3))
        return yes

    def check_candidate(self, d, phase):
        """Confirm, check and approach a candidate in d. Returns (end reason or None, whether anything was done)."""
        if not self.new_candidate(d):
            return None, False
        self.target_brg = self.target_h = None
        c = self.confirmed(phase)
        if c is None:
            return None, True
        xy = self.box_xy(c, c["box"])
        if self.a.relation and not self.ask_qwen(c):
            self.rejected.append(xy)
            self.mem.rejected.append(xy)
            self.stats["rejected"] += 1
            self.target_brg = self.target_h = None
            self.record("check", "reject", result="not the target", candidate_xy=[round(float(v), 2) for v in xy])
            return None, True
        res = self.approach()
        if res == "lost":
            self.target_brg = self.target_h = None
            return None, True
        return {"arrived": "stopped at the chair", "limit": "approach limit", "blocked": "blocked by an obstacle"}[res], True

    def learned(self):
        a = self.a
        start = rv.wait_pose(self.dog)
        for sub in ("memory", "qwen"):
            (self.out / sub).mkdir(exist_ok=True)
        self.mem = pl.LidarMemory(start, a.room_depth, a.room_width, a.room_door_m, a.room_lateral_m)
        self.mem.scan(np.array(start[:2]), self.lidar)
        prev = np.zeros(5, np.float32)
        stale, last_cov, n, fallback, tries = 0, 0.0, 0, False, 0
        dead = []                                # fallback subgoals that moved nothing and covered nothing (guard)
        d = self.look("door")
        while True:
            end, acted = self.check_candidate(d, "door" if n == 0 else "search")
            if end is not None:
                return end
            if acted and tries < 2:              # look again from here (at most twice without moving)
                tries += 1
                d = self.look("search")
                continue
            tries = 0
            pose = rv.wait_pose(self.dog)
            self.mem.scan(np.array(pose[:2]), self.lidar)
            found, src, model_goal, ms = 0.0, "coverage order", None, None
            if not fallback:
                img = rv.to_policy_image(d["rgb"], a.hfov)
                bev = self.mem.bev(*pose)
                cv2.imwrite(str(self.out / "memory" / f"step_{self.n:03d}.png"), cv2.cvtColor(bev, cv2.COLOR_RGB2BGR))
                r = self.ask_model({"op": "subgoal", "kind": "subgoal", "image": img.tobytes(), "bev": bev.tobytes(),
                                    "h": 240, "w": 320, "state": [float(v) for v in self.mem.state(prev, n)],
                                    "task": SUBGOAL_TASK})
                act = np.array(r["action"][:5], np.float32)
                found, ms = float(act[4]), float(r["s"])
                model_goal = pl.decode(pose, act)
                if found >= 0.5:
                    goal, src = pl.LidarMemory.clip(pose, model_goal), "model (found)"
                else:
                    goal, src = self.mem.grounded(pose, model_goal, a.hfov), "model, grounded"
                self.stats["subgoals"] += 1
            else:
                goal = self.mem.best(pose, a.hfov, exclude=dead)
                self.stats["fallback_subgoals"] += 1
            if goal is None:
                return "not found (search area covered)"
            self.record("plan", "subgoal", result=src, subgoal=[round(float(v), 2) for v in goal],
                        model_goal=None if model_goal is None else [round(float(v), 2) for v in model_goal],
                        found=round(found, 3), model_s=None if ms is None else round(ms, 3),
                        coverage=round(self.mem.covered_frac(), 3))
            r, _ = self.goto(goal[:2], "subgoal", watch=self.watch)
            if r != "seen":
                x, y, yaw = rv.wait_pose(self.dog)
                tr, deg = self.turn_by(rv.wrap(goal[2] - yaw))
                self.record("subgoal", "turn", result=tr, turned_deg=round(deg, 1))
            d = self.look("subgoal")
            prev = np.clip(pl.encode(pose, goal, found), -1.5, 1.5)
            n += 1
            cov = self.mem.covered_frac()
            if fallback and a.fallback_guard:    # a subgoal at the dog's own pose that adds no coverage: never again
                now = rv.wait_pose(self.dog)
                if (math.hypot(now[0] - pose[0], now[1] - pose[1]) < 0.1 and abs(rv.wrap(now[2] - pose[2])) < 0.2
                        and cov <= last_cov + 0.001):
                    dead.append([float(v) for v in goal])
                    self.record("plan", "drop", result="subgoal moved nothing and covered nothing: dropped")
            stale = 0 if cov > last_cov + 0.01 or found > 0.5 else stale + 1
            last_cov = max(cov, last_cov)
            if not fallback and stale >= PATIENCE:
                fallback = True
                self.record("plan", "fallback", result=f"no coverage progress in {PATIENCE} subgoals: coverage order")


def make_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", choices=["deterministic", "probabilistic", "learned"], required=True)
    ap.add_argument("--dog", choices=["mock", "shadow-ap", "shadow-sta", "wireless-ap", "wireless-sta"], required=True)
    ap.add_argument("--hardware", action="store_true")
    ap.add_argument("--dog-ip", default=None)
    ap.add_argument("--instruction", default="Find the blue chair and stop in front of it.",
                    help='the full instruction: "Find the <object> and stop in front of it."')
    ap.add_argument("--level", default=None, help="L0, L1, L2 or L3 (kept in header.json)")
    ap.add_argument("--trial", type=int, default=None, help="trial number (kept in header.json)")
    ap.add_argument("--hfov", type=float, default=74.9,
                    help="camera horizontal field of view, degrees (camera_hfov.json: 74.9)")
    ap.add_argument("--scan-m", default="1.5,3.0", help="deterministic: scan points, m along the start heading")
    ap.add_argument("--room-depth", type=float, default=None, help="probabilistic, learned: search area length, m")
    ap.add_argument("--room-width", type=float, default=None, help="probabilistic, learned: search area width, m")
    ap.add_argument("--room-door-m", type=float, default=0.5,
                    help="probabilistic, learned: distance from the dog's start to the search area's near edge, m")
    ap.add_argument("--room-lateral-m", type=float, default=0.0,
                    help="probabilistic, learned: search area center line left (+) of the dog's start heading, m")
    ap.add_argument("--contrast-colors", default=None, help="the other chairs' colors, e.g. red,gray")
    ap.add_argument("--model-port", type=int, default=6051, help="learned: phase2/hserver_p2.py port")
    ap.add_argument("--no-fallback-guard", dest="fallback_guard", action="store_false",
                    help="learned: keep the coverage order's subgoals that move nothing and cover nothing (the "
                         "simulation study's behavior); by default they are dropped")
    ap.add_argument("--t-max", type=float, default=240.0)
    ap.add_argument("--max-decisions", type=int, default=60)
    ap.add_argument("--test-video", default=None)
    ap.add_argument("--data-dir", default=str(Path.home() / "robot-team-data" / "phase2"))
    return ap


def prepare(a):
    """Derived settings: the OWLv2 phrase per method and whether the instruction holds a relation."""
    full = object_phrase(a.instruction)
    a.phrase = full
    a.relation = noun_phrase(full) != full
    a.det_phrase = noun_phrase(full) if a.method == "learned" else full
    return a


def run_episode(a, out, dog, lidar, det, sim=None):
    """One run: stand, search by the chosen method, stop; summary.json. Returns (end reason, Run)."""
    t0 = time.monotonic()
    run = Run(a, dog, lidar, det, out, t0)
    run.sim = sim
    end_reason = "error"
    try:
        dog.start(stand=True)
        run.motion_end_ns = time.monotonic_ns()
        end_reason = getattr(run, a.method)()
    except EndRun as e:
        end_reason = str(e)
    except Exception as e:
        end_reason = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        det.halt.set()
        try:
            dog.stop_move()
        finally:
            dog.close()
            run.log.close()
            if run.model is not None:
                run.model.close()
            summary = {"end_reason": end_reason, "actions": run.n, "decisions": run.decisions,
                       "duration_s": round(time.monotonic() - t0, 1), "t0_mono_ns": int(t0 * 1e9),
                       "final_clearance_m": run.clearance() if lidar else None, "folder": str(out),
                       "method": a.method, "level": a.level, "trial": a.trial,
                       "learned": run.stats if a.method == "learned" else None}
            (out / "summary.json").write_text(json.dumps(summary, indent=1))
            if lidar is not None and lidar.raw is not None and sim is None:
                np.savez_compressed(out / "lidar_last.npz", pts=lidar.raw, pose_xyyawz=np.array(lidar.raw_pose))
            if not getattr(a, "quiet", False):
                print(summary, flush=True)
    return end_reason, run


def make_out(a, stamp):
    tag = "_".join(t for t in (a.level, None if a.trial is None else f"t{a.trial}") if t)
    out = Path(a.data_dir) / f"{stamp}_{tag + '_' if tag else ''}{a.method}"
    for sub in ("inputs",) + (("belief",) if a.method == "probabilistic" else ()):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "header.json").write_text(json.dumps({
        "args": {k: v for k, v in vars(a).items() if not k.startswith("_")}, "instruction": a.instruction,
        "owl_query": "a " + a.det_phrase, "method": a.method, "method_name": METHOD_NAMES[a.method],
        "level": a.level, "trial": a.trial, "start_utc": stamp}, indent=1))
    return out


def main():
    a = prepare(make_parser().parse_args())
    if a.method in ("probabilistic", "learned") and (a.room_depth is None or a.room_width is None):
        raise SystemExit(f"--method {a.method} needs --room-depth and --room-width")
    if a.dog.endswith("-sta") and not a.dog_ip:
        raise SystemExit(f"--dog {a.dog} needs --dog-ip")
    if a.dog == "mock" and not a.test_video:
        raise SystemExit("--dog mock needs --test-video")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = make_out(a, stamp)
    if a.method == "learned":                       # fail here, before the dog, if the model server is not up
        Client(("127.0.0.1", a.model_port), authkey=b"aeb-vla").close()
    tap = rv.FrameTap()
    stop_video = threading.Event()
    contrast = a.contrast_colors.split(",") if a.contrast_colors else None
    det = Detector(tap, a.det_phrase, contrast, a.hfov)          # loads OWLv2 before the dog is touched
    video = None
    if a.dog == "mock":
        video = threading.Thread(target=rv.play_video, args=(tap, a.test_video, stop_video), daemon=True)
        video.start()
    else:
        rv.install_tap(tap)
    rv.REAL_CHECKLIST = CHECKLIST                     # build_dog shows this list before the real (moving) dog
    rv.FrontClearance = LidarView                     # build_dog then attaches a LidarView to the voxel map
    dog, lidar = rv.build_dog(a, out)
    det.start()
    try:
        run_episode(a, out, dog, lidar, det)
    finally:
        stop_video.set()
        if video is not None:                         # an OpenCV reader alive at interpreter exit aborts Python
            video.join(timeout=3.0)


if __name__ == "__main__":
    main()
