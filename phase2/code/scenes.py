"""Phase 2 scenes: chairs, the red toolbox and occluders placed in the held-out AEB rooms, per (room, seed, level).

    ~/Go2X_Tello_Team/.venv/bin/python phase2/scenes.py --seeds 1 [--out building_sim/results/phase2/scenes.json]

The dog starts just inside the room's first door (the door's inside point), facing in; tonight's real search area
has no door, and a start outside the door made the door frame block most straight-line approaches. The camera's view is the
real Go2 X's 74.9 degrees; "visible" means a free line of sight to the object's center within that view and 8 m;
"not visible" means no line of sight to any point of its footprint (center, corners, edge points). Walls, cabinets
and tables block the line of sight.

  L0  one blue chair, visible from the start
  L1  one blue chair, not visible from the start
  L2  three blue chairs and the red toolbox; the target chair's center within 0.6 m of the toolbox's edge, the other
      two at least 1.5 m from it; at least one distractor visible from the start
  L3  L2 with the target chair and the toolbox not visible from the start; at least one distractor visible

Occluders (L1 and L3 only, when the room alone does not hide the target): a cabinet (0.75 x 0.90 x 1.8 m, a vending
machine) and then also a table (1.5 x 0.75 x 0.75 m, closed body). Every object keeps 0.25 m from the others (the
target 0.07 m from the toolbox), 0.45 m from walls, and 1.2 m from the start and the door; the target must be
reachable: a path for the dog's body (0.3 m from walls, 0.35 m from objects) from the start to within 1.0 m of it.
Each (room, seed, level) has its own generator seed (CRC32 of "floor-room-seed-level"); a failure after the tries
is recorded and that scene is left out for every method.
"""
from __future__ import annotations

import argparse
import json
import math
import zlib
from collections import deque

import numpy as np

import p2world as W
from p2world import maps

INSTR = {"L0": "Find the blue chair and stop in front of it.",
         "L1": "Find the blue chair and stop in front of it.",
         "L2": "Find the blue chair next to the red toolbox and stop in front of it.",
         "L3": "Find the blue chair next to the red toolbox and stop in front of it."}
TRIES = 600


def room_box(fl, room, start):
    """The search area as the probabilistic and learned methods get it on the real dog: depth and width of the
    room in the start frame, distance from the start to the room's near edge, and the center line's offset."""
    rr, cc = fl.room_cells(room)
    P = fl.xy(rr, cc)
    x, y, yaw = start
    c, s = math.cos(yaw), math.sin(yaw)
    u = (P[:, 0] - x) * c + (P[:, 1] - y) * s
    v = -(P[:, 0] - x) * s + (P[:, 1] - y) * c
    u0, u1 = np.percentile(u, [1, 99])
    v0, v1 = np.percentile(v, [1, 99])
    u0 = max(float(u0), 0.3)
    return {"room_depth": round(float(u1 - u0), 2), "room_width": round(float(v1 - v0), 2),
            "room_door_m": round(u0, 2), "room_lateral_m": round(float(v0 + v1) / 2, 2)}


def reachable(fl, start, objects, goal_xy, near=1.0):
    ok = (fl.dist >= 0.3) & ~W.occ_grid(fl, objects, pad=0.35)
    r0, c0 = (int(v) for v in fl.cell(np.asarray(start[:2])))
    if not fl.inside(r0, c0):
        return False
    ok[r0, c0] = True
    gr, gc = fl.cell(np.asarray(goal_xy))
    k = int(round(near / fl.res))
    seen = np.zeros_like(ok)
    q = deque([(r0, c0)])
    seen[r0, c0] = True
    while q:
        r, c = q.popleft()
        if (r - gr) ** 2 + (c - gc) ** 2 <= k * k:
            return True
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = r + dr, c + dc
            if 0 <= a < fl.H and 0 <= b < fl.W and ok[a, b] and not seen[a, b]:
                seen[a, b] = True
                q.append((a, b))
    return False


class Placer:
    def __init__(self, fl, room, start, rng):
        self.fl, self.room, self.start, self.rng = fl, room, start, rng
        door = room["doors"][0]
        self.keep_out = [np.asarray(start[:2]), np.asarray(door["inside"]), np.asarray(door["mid"])]
        rr, cc = fl.room_cells(room, min_clear=0.45)
        self.P = fl.xy(rr, cc)
        self.dist = fl.dist[rr, cc]
        d = np.min([np.linalg.norm(self.P - k, axis=1) for k in self.keep_out], axis=0)
        self.P, self.dist = self.P[d >= 1.2], self.dist[d >= 1.2]

    def ok(self, obj, objects, gap=0.25):
        pts = W.outline(obj, n=3, shrink=0.0)
        r, c = self.fl.cell(pts)
        if not np.all(self.fl.inside(r, c)):
            return False
        if np.any(self.fl.dist[np.clip(r, 0, self.fl.H - 1), np.clip(c, 0, self.fl.W - 1)] < 0.25):
            return False
        if self.fl.dist[self.fl.cell(np.array(obj[1:3]))] < 0.45 and obj[0] != "table":
            return False
        for o in objects:
            g = 0.07 if {o[4] if len(o) > 4 else "", obj[4] if len(obj) > 4 else ""} == {"target", "toolbox"} else gap
            if np.min(W.rect_dist(*W.outline(obj, 3, 0.0).T, o)) < g or np.min(W.rect_dist(*W.outline(o, 3, 0.0).T, obj)) < g:
                return False
        return True

    def sample(self, kind, role, objects, where=None, tries=60, min_clear=0.45):
        m = self.dist >= min_clear
        if where is not None:
            m &= where(self.P)
        idx = np.nonzero(m)[0]
        if not len(idx):
            return None
        for _ in range(tries):
            p = self.P[self.rng.choice(idx)] + self.rng.uniform(-0.05, 0.05, 2)
            yaw = float(self.rng.uniform(-math.pi, math.pi))
            if kind in ("cabinet", "table"):        # faces the start roughly (front panel toward the dog), on 90 deg
                to = math.atan2(self.start[1] - p[1], self.start[0] - p[0])
                yaw = to + float(self.rng.choice([0.0, math.pi / 2, -math.pi / 2])) if kind == "table" else to
            o = (kind, float(p[0]), float(p[1]), yaw, role)
            if self.ok(o, objects):
                return o
        return None


def near_toolbox(tb, lo, hi):
    return lambda P: (W.rect_dist(P[:, 0], P[:, 1], tb) >= lo) & (W.rect_dist(P[:, 0], P[:, 1], tb) <= hi)


def make(fl, room, start, level, rng):
    pl = Placer(fl, room, start, rng)
    if len(pl.P) < 10:
        return None, "room too small"
    hide = level in ("L1", "L3")
    for t in range(TRIES):
        n_occ = 0 if not hide else (0 if t < TRIES // 4 else (1 if t < TRIES // 2 else 2))
        objs = []
        for k in range(n_occ):
            o = pl.sample("cabinet" if k == 0 else "table", "occluder", objs,
                          where=lambda P: (np.linalg.norm(P - start[:2], axis=1) >= 2.0) & (np.linalg.norm(P - start[:2], axis=1) <= 6.0),
                          min_clear=0.55 if k == 0 else 0.5)
            if o is None:
                break
            objs.append(o)
        if len(objs) < n_occ:
            continue
        occ = [o for o in objs if o[4] == "occluder"]
        if level in ("L0", "L1"):
            o = pl.sample("chair", "target", objs)
            if o is None:
                continue
            if level == "L0" and not W.visible_center(fl, start, o, occ):
                continue
            if level == "L1" and W.visible_any(fl, start, o, occ):
                continue
            objs.append(o)
        else:
            tb = pl.sample("toolbox", "toolbox", objs)
            if tb is None or (level == "L3" and W.visible_any(fl, start, tb, occ)):
                continue
            objs.append(tb)
            tg = pl.sample("chair", "target", objs, where=near_toolbox(tb, 0.30, 0.6), min_clear=0.4)
            if tg is None or (level == "L3" and W.visible_any(fl, start, tg, occ)):
                continue
            objs.append(tg)
            far = lambda P: W.rect_dist(P[:, 0], P[:, 1], tb) >= 1.5  # noqa: E731
            ds = []
            for _ in range(2):
                d = pl.sample("chair", "distractor", objs + ds, where=far)
                if d is None:
                    break
                ds.append(d)
            if len(ds) < 2 or not any(W.visible_center(fl, start, d, occ) for d in ds):
                continue
            objs += ds
        target = next(o for o in objs if o[4] == "target")
        if not reachable(fl, start, [o for o in objs if o is not target], target[1:3]):
            continue
        return objs, f"try {t + 1}"
    return None, f"no scene in {TRIES} tries"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--levels", default="L0,L1,L2,L3")
    ap.add_argument("--split", default="heldout", help="heldout (the study) or train (debugging only)")
    ap.add_argument("--out", default=str(W.TEAM / "building_sim/results/phase2/scenes.json"))
    a = ap.parse_args()
    sp = json.loads((W.TEAM / "building_sim/results/split.json").read_text())
    try:
        old = json.loads(open(a.out).read())
    except (OSError, ValueError):
        old = {"scenes": [], "failed": []}
    have = {s["id"] for s in old["scenes"]} | {f["id"] for f in old["failed"]}
    for r in sp[a.split]:
        fl = maps.floor(r["floor"])
        room = next(x for x in fl.target_rooms() if x["id"] == r["room"])
        door = room["doors"][0]
        d = door["inside"] - door["outside"]
        start = np.array([door["inside"][0], door["inside"][1], math.atan2(d[1], d[0])])
        box = room_box(fl, room, start)
        for seed in range(a.seed0, a.seed0 + a.seeds):
            for lv in a.levels.split(","):
                sid = f"f{r['floor']}_{r['room']}_s{seed}_{lv}"
                if sid in have:
                    continue
                rng = np.random.default_rng(zlib.crc32(f"{r['floor']}-{r['room']}-{seed}-{lv}".encode()))
                objs, why = make(fl, room, start, lv, rng)
                if objs is None:
                    old["failed"].append({"id": sid, "why": why})
                    print(sid, "FAILED", why, flush=True)
                    continue
                old["scenes"].append({"id": sid, "floor": r["floor"], "room": r["room"], "room_name": room["name"],
                                      "seed": seed, "level": lv, "instruction": INSTR[lv],
                                      "start": [round(float(v), 3) for v in start], **box,
                                      "objects": [[o[0], round(o[1], 3), round(o[2], 3), round(o[3], 3), o[4]] for o in objs],
                                      "note": why})
                print(sid, why, [o[0] + ":" + o[4] for o in objs], flush=True)
        open(a.out, "w").write(json.dumps(old, indent=1))
    n = {lv: sum(s["level"] == lv for s in old["scenes"]) for lv in a.levels.split(",")}
    print("scenes", n, "failed", len(old["failed"]))


if __name__ == "__main__":
    main()
