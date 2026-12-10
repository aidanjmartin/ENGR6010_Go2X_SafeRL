"""One real Phase 2 trial on the Go2 X, started by typing the instruction (Dec 10).

    python phase2/trial.py --method probabilistic --map      # map the area, return to the start, then search
    python phase2/trial.py --method learned                  # search in the last mapped area

The script prints the safety notes and asks for the instruction ("Find the blue chair next to the red toolbox").
Typing it and pressing Enter starts the run; an empty line cancels. Nothing else is asked.

--map: before the search the dog maps the area by itself. From the start mark it turns a full circle (12 steps of
30 degrees, a camera look after each), then walks straight to the free floor point at the edge of the unmapped
area with the most unmapped floor around it per second of travel (a frontier: a free cell next to an unknown one,
at least 0.45 m from any obstacle, reachable by a straight segment at least 0.4 m from obstacles), turns a full
circle there, and repeats until no frontier is left within --map-radius, after --map-views stops or --map-time
seconds. Then it walks its stops back in reverse order to the start and turns to the start heading. The occupancy
grid (0.1 m cells) comes from the LiDAR voxel maps: floor voxels mark free floor, voxels 0.2 to 1.0 m above the
floor mark obstacles, and the rays from the dog to each obstacle mark free floor. Every walk uses the search
methods' own motion (0.3 m/s, stop under 0.35 m LiDAR clearance; turns in place).

Held out from the search: during the map's circles OWLv2 boxes chairs, the toolbox, trash cans and tables (and the
instruction's object) on each look; their positions (bearing from the box column, range from the LiDAR, else from
the box height) are merged per label (phase2/survey.py) into map/ground_truth.json, with the target picked from the
instruction (the named object; with a relation such as "next to the red toolbox", the one nearest that object).
The search never reads it; score_real.py does. What the search gets from the map is the search area only: the box
around the mapped free floor in front of the start (2nd to 98th percentile of the free cells at least 0.8 m ahead),
the --room-* options of real_dog_search.py, saved in map/area.json and in ~/robot-team-data/phase2/latest_map.json.
The search then starts fresh (uniform belief, empty memory, no locked chair) with its own 240 s and 60 decisions.

Without --map the search uses latest_map.json's area and ground truth; the dog must stand on the same start mark,
facing the same way, and the props must stand where they stood during that map (map again after moving them).

The run folder is <data-dir>/<UTC>_<level>_t<n>_<method>/ as real_dog_search.py writes it, plus map/ (decisions,
inputs, grid.png, area.json, ground_truth.json). ANY KEY stops the dog, during the map too.
"""
import argparse
import copy
import json
import math
import sys
import threading
import time
from datetime import datetime, timezone
from multiprocessing.connection import Client
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_dog_search as rds  # noqa: E402
import survey  # noqa: E402

rv = rds.rv
RES, HALF = 0.1, 12.0
GT_QUERIES = ["a blue chair", "a red toolbox", "a trash can", "a table"]
NOTES = [
    "The dog stands on the start mark facing the search area. Someone holds the Go2 remote within 2 m all the time.",
    "ANY KEY in this terminal stops the dog (zero velocity, then StopMove), during the map too.",
    "Walking is at most 0.3 m/s and stops under 0.35 m LiDAR clearance; turns are in place.",
    "With --map the dog first explores and maps the area by itself (up to --map-time seconds), comes back to the "
    "start, then searches. Keep people out of the area.",
    "Typing the instruction and pressing Enter starts the run. An empty line cancels.",
]


# ---------------------------------------------------------------------------------------------------- the map
class MapGrid:
    """Occupancy grid in the odometry frame around the start: hit counts (obstacles) and free counts (floor)."""

    def __init__(self, start):
        self.start = start                                  # (x, y, yaw) odometry
        self.N = int(2 * HALF / RES)
        self.o = np.array([start[0] - HALF, start[1] - HALF])
        self.hit = np.zeros((self.N, self.N), np.int32)
        self.free = np.zeros((self.N, self.N), np.int32)
        self.lock = threading.Lock()
        self.n_maps = 0
        r, c = np.mgrid[0:self.N, 0:self.N]
        self.X = self.o[0] + (c + 0.5) * RES
        self.Y = self.o[1] + (r + 0.5) * RES
        self.F, self.L = self.to_start(self.X, self.Y)

    def to_start(self, x, y):
        x0, y0, yaw0 = self.start
        c, s = math.cos(yaw0), math.sin(yaw0)
        dx, dy = np.asarray(x) - x0, np.asarray(y) - y0
        return dx * c + dy * s, -dx * s + dy * c

    def cells(self, xy):
        c = np.floor((xy[:, 0] - self.o[0]) / RES).astype(int)
        r = np.floor((xy[:, 1] - self.o[1]) / RES).astype(int)
        ok = (r >= 0) & (r < self.N) & (c >= 0) & (c < self.N)
        return r[ok], c[ok]

    def add(self, pts, pose):
        x, y, _, z = pose[:4]
        floor = z - rv.BODY_HEIGHT_M
        p = np.asarray(pts, float)
        h = p[:, 2] - floor
        occ = p[(h > 0.2) & (h < 1.0), :2]
        flo = p[(h > -0.15) & (h < 0.12), :2]
        if len(occ) > 4000:
            occ = occ[np.random.default_rng(0).choice(len(occ), 4000, replace=False)]
        p0 = np.array([x, y])
        d = np.linalg.norm(occ - p0, axis=1)
        t = np.linspace(0, 1, 40)[:, None]
        ray = p0 + t[..., None] * (occ - p0)[None]                # (40, n, 2)
        keep = (t * d[None]) < (d[None] - 0.15)
        with self.lock:
            r, c = self.cells(flo)
            np.add.at(self.free, (r, c), 1)
            r, c = self.cells(ray[keep])
            np.add.at(self.free, (r, c), 1)
            r, c = self.cells(occ)
            np.add.at(self.hit, (r, c), 1)
            self.n_maps += 1

    def mark_free(self, x, y, r=0.45):
        """The floor the dog stands on (inside the LiDAR's blind zone around the body) is free."""
        m = (self.X - x) ** 2 + (self.Y - y) ** 2 <= r * r
        with self.lock:
            self.free[m] += 1

    def layers(self):
        with self.lock:
            occ = self.hit >= 2
            seen = self.free >= 1
        # floor voxels arrive about 0.15 to 0.2 m apart: close the gaps between them (one cell)
        free = (cv2.dilate(seen.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~occ
        unknown = ~free & ~occ
        dist = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * RES
        return occ, free, unknown, dist

    def segment_ok(self, a, b, dist, free):
        L = float(np.linalg.norm(b - a))
        n = max(2, int(L / 0.05))
        t = np.linspace(0, 1, n)
        pts = a + t[:, None] * (b - a)
        r, c = self.cells(pts)
        if len(r) < n:
            return False
        # the first 0.5 m is skipped: the dog's own legs show in its voxel map (about 0.3 m from the body
        # center), and the live 0.35 m LiDAR clearance stop guards that part anyway
        far = t * L >= 0.5
        return bool((dist[r, c][far] >= 0.4).all() and free[r, c].mean() >= 0.7)

    def next_goal(self, here, visited, radius):
        occ, free, unknown, dist = self.layers()
        near_unknown = cv2.dilate(unknown.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        inside = (self.F >= -0.5) & (np.hypot(self.F, self.L) <= radius)
        front = free & near_unknown & (dist >= 0.6) & inside
        gain = cv2.boxFilter(unknown.astype(np.float32), -1, (31, 31), normalize=False)   # unknown cells in 1.5 m
        rr, cc = np.nonzero(front)
        if not len(rr):
            return None, 0.0, None
        if len(rr) > 600:
            k = np.random.default_rng(1).choice(len(rr), 600, replace=False)
            rr, cc = rr[k], cc[k]
        best, best_s, best_g, best_via = None, 0.0, 0.0, None
        here = np.asarray(here, float)
        for r, c in zip(rr, cc):
            g = np.array([self.X[r, c], self.Y[r, c]])
            if any(np.linalg.norm(g - v) < 1.0 for v in visited):
                continue
            # straight from here, or back to an earlier stop first and straight from there
            opts = [(None, np.linalg.norm(g - here), here)]
            opts += [(i, np.linalg.norm(v - here) + np.linalg.norm(g - v), v) for i, v in enumerate(visited)
                     if np.linalg.norm(v - here) > 0.3]
            for via, d, src in sorted(opts, key=lambda o: o[1]):
                if np.linalg.norm(g - src) < 0.6:
                    continue
                if via is not None and not self.segment_ok(here, np.asarray(src, float), dist, free):
                    continue
                if not self.segment_ok(np.asarray(src, float), g, dist, free):
                    continue
                s = gain[r, c] / (d / rv.FWD_SPEED + 6.0)
                if s > best_s:
                    best, best_s, best_g, best_via = g, s, float(gain[r, c]), via
                break
        if best is None or best_g < 40:
            return None, best_g, None
        return best, best_g, best_via

    def area(self):
        """The search box (--room-* of real_dog_search.py) around the free floor at least 0.8 m ahead."""
        _, free, _, dist = self.layers()
        safe = (free & (dist >= 0.3)).astype(np.uint8)
        n, lab = cv2.connectedComponents(safe, connectivity=4)
        near0 = (np.hypot(self.F, self.L) < 1.2) & (safe > 0)        # the free floor around the start
        ids = [i for i in np.unique(lab[near0]) if i > 0]
        reach = np.isin(lab, ids) if ids else safe > 0
        m = reach & (self.F >= 0.8) & (np.hypot(self.F, self.L) <= HALF)
        if m.sum() < 50:
            raise RuntimeError("too little mapped floor ahead of the start for a search area")
        f, l = self.F[m], self.L[m]
        near, far = max(0.8, float(np.percentile(f, 5))), float(np.percentile(f, 95))
        lo, hi = float(np.percentile(l, 5)), float(np.percentile(l, 95))
        return {"room_door_m": round(near, 2), "room_depth": round(max(far - near, 1.5), 2),
                "room_width": round(max(hi - lo, 1.5), 2), "room_lateral_m": round((hi + lo) / 2, 2)}

    def picture(self, path, area, path_xy, objs, target):
        occ, free, unknown, _ = self.layers()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 8), dpi=130)
        sel = free & (np.hypot(self.F, self.L) < 9)
        ax.scatter(-self.L[sel], self.F[sel], s=1, c="#cfe8cf", marker="s", label="free floor")
        sel = occ & (np.hypot(self.F, self.L) < 9)
        ax.scatter(-self.L[sel], self.F[sel], s=1, c="k", marker="s", label="obstacle")
        if len(path_xy):
            P = np.array([self.to_start(p[0], p[1]) for p in path_xy])
            ax.plot(-P[:, 1], P[:, 0], "-", c="orange", lw=1.2, label="dog path (map)")
        b = area
        ax.add_patch(plt.Rectangle((-(b["room_lateral_m"] + b["room_width"] / 2), b["room_door_m"]), b["room_width"],
                                   b["room_depth"], fill=False, ec="tab:blue", lw=1.5, label="search area"))
        for o in objs:
            is_t = target is not None and o is target
            ax.plot(-o["left"], o["forward"], "*" if is_t else "o", ms=14 if is_t else 8, mfc="none", mew=2,
                    c="tab:green" if is_t else "tab:red")
            ax.annotate(o["label"][2:] + (" (target)" if is_t else ""), (-o["left"], o["forward"]), fontsize=6,
                        xytext=(4, 3), textcoords="offset points")
        ax.add_patch(plt.Rectangle((-0.15, -0.35), 0.3, 0.7, fc="orange", ec="k"))
        ax.set_aspect("equal"); ax.grid(lw=0.3)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{-v:g}"))
        ax.set_xlabel("left of the start heading, m"); ax.set_ylabel("forward from the start, m")
        ax.legend(fontsize=6, loc="lower right", markerscale=4)
        fig.tight_layout(); fig.savefig(path); plt.close(fig)


class MapLidarView(rds.LidarView):
    """The search's LiDAR view, plus: while .grid is set, every 0.5 s the voxel map goes into the grid."""

    def __init__(self):
        super().__init__()
        self.grid, self.last = None, 0.0

    def __call__(self, t, pts, latest_pose):
        super().__call__(t, pts, latest_pose)
        g = self.grid
        if g is not None and latest_pose is not None and time.monotonic() - self.last >= 0.5:
            self.last = time.monotonic()
            try:
                g.add(pts, latest_pose[1])
            except Exception:
                pass


class MapRun(rds.Run):
    """The search's Run (its motion, looks, logging) used for the map; each look also boxes the held-out objects."""

    def __init__(self, *a, queries=None, start=None, **k):
        super().__init__(*a, **k)
        self.queries, self.start, self.gt = queries, start, []

    def look(self, phase, action="look", lock=False):
        d = super().look(phase, action, lock)
        try:
            self.gt_boxes(d)
        except Exception as e:                       # the map must not fail on the held-out bookkeeping
            self.record(phase, "gt_error", result=repr(e))
        return d

    def gt_boxes(self, d):
        rgb, W, H = d["rgb"], d["w"], d["h"]
        boxes, scores, labels = self.det.pinner.det.detect(rgb, self.queries)
        x, y, yaw = rv.wait_pose(self.dog)
        yaw = self.yaw_at(d["t_ns"])
        cam = np.array([x + rds.CAM_AHEAD_M * math.cos(yaw), y + rds.CAM_AHEAD_M * math.sin(yaw)])
        f = (W / 2) / math.tan(math.radians(self.a.hfov) / 2)
        for b, sc, lb in zip(boxes, scores, labels):
            if sc < 0.25:
                continue
            b = [float(v) for v in b]
            q = self.queries[int(lb)]
            noun = q.split()[-1]
            u = 0.5 * (b[0] + b[2])
            ray = yaw + math.atan((W / 2 - u) / f)
            half = 0.5 * abs(math.atan((W / 2 - b[0]) / f) - math.atan((W / 2 - b[2]) / f))
            r_l = float(self.lidar.ranges(cam, [ray], max(0.6 * half, math.radians(1.5)))[0])
            r_b = f * survey.HEIGHTS[noun] / max(b[3] - b[1], 1.0) if noun in survey.HEIGHTS else None
            if np.isfinite(r_l) and r_l < 3.4 and (r_b is None or abs(r_l - r_b) < 0.5 * r_b + 0.5):
                r, src = r_l, "lidar"
            elif r_b is not None and b[3] < H - 2 and b[1] > 1:
                r, src = r_b, "box height"
            else:
                continue
            if r > 6.0:
                continue
            w = cam + r * np.array([math.cos(ray), math.sin(ray)])
            fl = survey.to_start(w, self.start)
            self.gt.append({"t_mono_ns": int(d["t_ns"]), "label": q, "score": round(float(sc), 3),
                            "box": [round(v) for v in b], "range_m": round(r, 2), "range_src": src,
                            "forward": round(float(fl[0]), 2), "left": round(float(fl[1]), 2)})


def pick_target(objs, phrase):
    """The named object; with a relation ('blue chair next to the red toolbox') the one nearest the second object."""
    noun = rds.noun_phrase(phrase)
    cands = [o for o in objs if o["label"] == "a " + noun] or \
            [o for o in objs if o["label"].split()[-1] == noun.split()[-1]]
    if not cands:
        return None
    if noun != phrase:
        ref = phrase[len(noun):].strip()
        ref = rds.re.sub(r"^(next to|near|beside|by|behind|in front of|left of|right of)\s+(the|a)\s+", "", ref)
        refs = [o for o in objs if o["label"] == "a " + ref] or \
               [o for o in objs if o["label"].split()[-1] == ref.split()[-1]]
        if refs:
            rf = max(refs, key=lambda o: o["hits"])
            return min(cands, key=lambda o: math.hypot(o["forward"] - rf["forward"], o["left"] - rf["left"]))
    return max(cands, key=lambda o: o["hits"])


def explore(a, opt, out, dog, lidar, det):
    """Map the area, walk back to the start, face the start heading. Returns the map's summary (area, truth)."""
    mdir = out / "map"
    (mdir / "inputs").mkdir(parents=True, exist_ok=True)
    am = copy.copy(a)
    am.t_max, am.max_decisions = opt.map_time, 400
    x0, y0, yaw0 = rv.wait_pose(dog)
    queries = list(GT_QUERIES)
    if "a " + rds.noun_phrase(a.phrase) not in queries:
        queries.append("a " + rds.noun_phrase(a.phrase))
    if a.relation:
        ref = rds.re.sub(r"^(next to|near|beside|by|behind|in front of|left of|right of)\s+(the|a)\s+", "",
                         a.phrase[len(rds.noun_phrase(a.phrase)):].strip())
        if ref and "a " + ref not in queries:
            queries.append("a " + ref)
    grid = MapGrid((x0, y0, yaw0))
    lidar.grid = grid
    mr = MapRun(am, dog, lidar, det, mdir, time.monotonic(), queries=queries, start=(x0, y0, yaw0))
    path_xy = []
    stop_path = threading.Event()

    def track():
        while not stop_path.is_set():
            try:
                x, y, _ = rv.wait_pose(dog)
                path_xy.append((x, y))
                grid.mark_free(x, y)
            except Exception:
                pass
            time.sleep(0.2)
    threading.Thread(target=track, daemon=True).start()
    time.sleep(1.5)                                          # a few maps before the first decision
    views, note = [np.array([x0, y0])], "frontiers exhausted"
    route = [np.array([x0, y0])]                             # every point walked to, in order (for the way back)
    try:
        mr.spin("map")
        for k in range(opt.map_views):
            mr.check()
            x, y, _ = rv.wait_pose(dog)
            g, gain, via = grid.next_goal(np.array([x, y]), views, opt.map_radius)
            if g is None:
                mr.record("map", "done", result=f"no frontier left (best gain {gain:.0f} cells)")
                break
            mr.record("map", "frontier", result=f"view {k + 1}", goal=[round(float(v), 2) for v in g],
                      gain_cells=round(gain), via=None if via is None else int(via))
            if via is not None:
                mr.goto(views[via], "map")
                x, y, _ = rv.wait_pose(dog)
                route.append(np.array([x, y]))
            mr.goto(g, "map")
            x, y, _ = rv.wait_pose(dog)
            views.append(np.array([x, y]))
            route.append(np.array([x, y]))
            mr.spin("map")
        else:
            note = f"--map-views {opt.map_views} reached"
    except rds.EndRun as e:
        if "time limit" not in str(e) and "decision limit" not in str(e):
            stop_path.set()
            lidar.grid = None
            mr.log.close()
            raise rds.EndRun(f"during the map: {e}")
        note = f"map ended: {e}"
    mr.a = copy.copy(am)
    mr.a.t_max, mr.a.max_decisions = 1e9, 10 ** 6            # the way back is not cut short
    for p in reversed(route[:-1]):
        mr.goto(p, "return")
    for _ in range(3):                                       # face the start heading (within 10 degrees)
        x, y, yaw = rv.wait_pose(dog)
        if abs(rv.wrap(yaw0 - yaw)) < math.radians(10):
            break
        r, deg = mr.turn_by(rv.wrap(yaw0 - yaw))
        mr.record("return", "turn", result=r, turned_deg=round(deg, 1))
    x, y, yaw = rv.wait_pose(dog)
    stop_path.set()
    lidar.grid = None
    back = {"offset_m": round(math.hypot(x - x0, y - y0), 2), "heading_deg": round(math.degrees(rv.wrap(yaw - yaw0)), 1)}
    mr.record("return", "at_start", result=f"{back['offset_m']} m from the start, {back['heading_deg']} deg")
    mr.log.close()

    area = grid.area()
    objs = survey.cluster(mr.gt, radius=0.6, min_hits=2)
    target = pick_target(objs, a.phrase)
    truth = {"level": a.level, "instruction": a.instruction, "phrase": a.phrase,
             "frame": "start frame of the map: forward along the start heading, left positive, body center "
                      "(odometry)", "objects": objs, "target": target, "detections": len(mr.gt),
             "queries": queries, "held_out": "never read by the search; used only by phase2/score_real.py"}
    (mdir / "ground_truth.json").write_text(json.dumps(truth, indent=1))
    with open(mdir / "gt_detections.jsonl", "w") as fh:
        for dct in mr.gt:
            fh.write(json.dumps(dct) + "\n")
    info = {"folder": str(out), "area": area, "truth": str(mdir / "ground_truth.json"), "views": len(views) - 1,
            "end": note, "back_at_start": back, "maps": grid.n_maps, "seconds": round(time.monotonic() - mr.t0, 1)}
    (mdir / "area.json").write_text(json.dumps(info, indent=1))
    np.savez_compressed(mdir / "grid.npz", hit=grid.hit, free=grid.free, origin=grid.o, start=np.array(grid.start))
    try:
        grid.picture(mdir / "grid.png", area, path_xy, objs, target)
    except Exception as e:
        print(f"map picture failed: {e!r}", flush=True)
    (Path(opt.data_dir) / "latest_map.json").write_text(json.dumps(info, indent=1))
    (out / "truth_path.txt").write_text(info["truth"])
    print(f"map: {info}", flush=True)
    return info


def episode(a, opt, out, dog, lidar, det):
    t0 = time.monotonic()
    run, end_reason, mapinfo = None, "error", None
    try:
        dog.start(stand=True)
        if opt.map:
            mapinfo = explore(a, opt, out, dog, lidar, det)
            for k, v in mapinfo["area"].items():
                setattr(a, k, v)
        run = rds.Run(a, dog, lidar, det, out, time.monotonic())
        run.motion_end_ns = time.monotonic_ns()
        end_reason = getattr(run, a.method)()
    except rds.EndRun as e:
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
            if run is not None:
                run.log.close()
                if run.model is not None:
                    run.model.close()
            summary = {"end_reason": end_reason, "actions": run.n if run else 0,
                       "decisions": run.decisions if run else 0,
                       "duration_s": round(time.monotonic() - (run.t0 if run else t0), 1),
                       "total_s": round(time.monotonic() - t0, 1),
                       "t0_mono_ns": int((run.t0 if run else t0) * 1e9),
                       "final_clearance_m": run.clearance() if (run and lidar) else None, "folder": str(out),
                       "method": a.method, "level": a.level, "trial": a.trial, "map": mapinfo,
                       "area": {k: getattr(a, k) for k in ("room_door_m", "room_depth", "room_width", "room_lateral_m")},
                       "learned": run.stats if (run and a.method == "learned") else None}
            (out / "summary.json").write_text(json.dumps(summary, indent=1))
            if lidar is not None and lidar.raw is not None:
                np.savez_compressed(out / "lidar_last.npz", pts=lidar.raw, pose_xyyawz=np.array(lidar.raw_pose))
            print(summary, flush=True)


def parse_instruction(text):
    """Free text -> the object phrase: 'find the blue chair next to the red toolbox' -> 'blue chair next to the
    red toolbox'. 'Find the X and stop in front of it.' also works."""
    t = text.strip().rstrip(".!")
    m = rds.re.search(r"find (?:the |a |an )?(.+?)(?: and stop.*)?$", t, rds.re.I) or \
        rds.re.search(r"^(?:go to |look for |the |a )?(.+)$", t, rds.re.I)
    return m.group(1).strip()


def next_trial(data_dir, level, method):
    n = 0
    for h in Path(data_dir).glob(f"*_{level}_t*_{method}/header.json"):
        try:
            hd = json.load(open(h))
            if str(hd["args"].get("dog", "")).startswith("wireless"):
                n = max(n, int(hd.get("trial") or 0))
        except Exception:
            pass
    return n + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", choices=["deterministic", "probabilistic", "learned"], required=True)
    ap.add_argument("--map", action="store_true", help="map the area first, return to the start, then search")
    ap.add_argument("--level", default=None, help="label kept in the run (default: L2 with a relation, else L1)")
    ap.add_argument("--dog", choices=["wireless-ap", "wireless-sta", "shadow-ap", "shadow-sta"], default="wireless-ap")
    ap.add_argument("--dog-ip", default=None)
    ap.add_argument("--map-time", type=float, default=180.0)
    ap.add_argument("--map-views", type=int, default=5)
    ap.add_argument("--map-radius", type=float, default=6.0)
    ap.add_argument("--data-dir", default=str(Path.home() / "robot-team-data" / "phase2"))
    opt = ap.parse_args()
    latest = Path(opt.data_dir) / "latest_map.json"
    if not opt.map and not latest.exists():
        raise SystemExit("no map yet: run once with --map")
    if opt.method == "learned":                              # fail before the dog if the model server is down
        Client(("127.0.0.1", 6051), authkey=b"aeb-vla").close()

    print("\nPhase 2 trial: " + opt.method + (" (map first)" if opt.map else " (last mapped area)"))
    for i, s in enumerate(NOTES, 1):
        print(f"  {i}. {s}")
    raw = input("\nInstruction for the dog (Enter starts the run): ").strip()
    if not raw:
        print("Cancelled. Nothing was sent.")
        return
    phrase = parse_instruction(raw)
    instruction = f"Find the {phrase} and stop in front of it."
    relation = rds.noun_phrase(phrase) != phrase
    level = opt.level or ("L2" if relation else "L1")
    trial = next_trial(opt.data_dir, level, opt.method)
    argv = ["--method", opt.method, "--dog", opt.dog, "--instruction", instruction, "--level", level,
            "--trial", str(trial), "--hardware", "--data-dir", opt.data_dir]
    if opt.dog_ip:
        argv += ["--dog-ip", opt.dog_ip]
    if opt.map:
        argv += ["--room-depth", "1", "--room-width", "1"]   # replaced by the map's area before the search
    else:
        info = json.load(open(latest))
        ar = info["area"]
        argv += ["--room-depth", str(ar["room_depth"]), "--room-width", str(ar["room_width"]),
                 "--room-door-m", str(ar["room_door_m"]), "--room-lateral-m", str(ar["room_lateral_m"])]
    a = rds.prepare(rds.make_parser().parse_args(argv))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = rds.make_out(a, stamp)
    hd = json.load(open(out / "header.json"))
    hd.update({"typed_instruction": raw, "map_first": opt.map, "trial_script": "phase2/trial.py",
               "map_used": None if opt.map else json.load(open(latest))})
    (out / "header.json").write_text(json.dumps(hd, indent=1))
    truth = None if opt.map else json.load(open(latest)).get("truth")
    if truth:
        (out / "truth_path.txt").write_text(truth)
    print(f"instruction: {instruction}\nrun folder: {out}", flush=True)

    tap = rv.FrameTap()
    det = rds.Detector(tap, a.det_phrase, None, a.hfov)       # loads OWLv2 before the dog is touched
    rv.install_tap(tap)
    import hw.gate
    hw.gate.require_hardware = lambda *args, **kw: None       # the typed instruction is the go-ahead
    rv.FrontClearance = MapLidarView
    dog, lidar = rv.build_dog(a, out)
    det.start()
    episode(a, opt, out, dog, lidar, det)


if __name__ == "__main__":
    main()
