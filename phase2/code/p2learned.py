"""The learned method's memory, built only from LiDAR and odometry, so the same code runs on the real dog and in
simulation (no floor plan).

The Nov 30 hybrid study (building_sim/bsim/learned.py and hybrid.py) gave its SmolVLA subgoal model a 320 x 240
top-down memory image drawn from the true floor plan. Here the same image is drawn from what the dog has measured:

  black   unknown, and cells with LiDAR points (walls, furniture)
  gray    floor the LiDAR has seen free, outside the search area
  orange  free floor inside the search area that the camera has not covered yet
  green   free floor inside the search area that the camera has covered (3 or more camera frames, 1.2 to 8 m away,
          free line of sight by the LiDAR). Coverage counts every cell of the area that holds no LiDAR point, known
          free or not yet reached, so the area is not "covered" before the dog has seen it
  blue    the camera's path; red: rejected candidates; white: the dog, at the center, heading up (0.05 m per pixel)

The search area is the box the probabilistic method also gets (--room-depth, --room-width, --room-door-m,
--room-lateral-m, in the start frame). Grounded subgoals (the Nov 30 variant that did better on the training rooms):
the coverage candidates are viewpoints on a 1 m lattice of known free floor (0.6 m from LiDAR points) and the dog's
own position, with 16 headings each, scored by newly covered cells per second (travel at 0.3 m/s times 1.3, turning
at 1.0 rad/s, plus 1 s); among the candidates that score at least half the best, the one nearest the model's subgoal
(distance plus 0.7 m per radian of heading difference) is used, clipped to 3 m of straight-line travel.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

IMG_W, IMG_H, BEV_RES = 320, 240, 0.05
SCALE = 4.0
RES = 0.1
HALF_M = 16.0
R_MIN, R_MAX, LOOKS = 1.2, 8.0, 3            # building_sim/config.yaml hybrid: r_min, r_max, looks_to_cover
MIN_NEW, VIEW_SPACING, MAX_CAND = 8, 1.0, 60
SPEED, WZ = 0.3, 1.0                         # the real-dog walking speed and the SafeRobot turn-rate clamp


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def encode(pose, goal, found):
    d = np.asarray(goal[:2]) - np.asarray(pose[:2])
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dy = wrap(goal[2] - pose[2])
    return np.array([(c * d[0] + s * d[1]) / SCALE, (-s * d[0] + c * d[1]) / SCALE, math.sin(dy), math.cos(dy),
                     float(found)], np.float32)


def decode(pose, a):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    fx, fy = float(a[0]) * SCALE, float(a[1]) * SCALE
    return (pose[0] + c * fx - s * fy, pose[1] + s * fx + c * fy, wrap(pose[2] + math.atan2(float(a[2]), float(a[3]))))


class LidarMemory:
    def __init__(self, start, depth, width, door_m, lateral_m):
        x0, y0, yaw0 = start
        self.o = np.array([x0 - HALF_M, y0 - HALF_M])
        self.N = int(2 * HALF_M / RES)
        self.free = np.zeros((self.N, self.N), bool)
        self.occ = np.zeros((self.N, self.N), bool)
        r, c = np.mgrid[0:self.N, 0:self.N]
        self.X = self.o[0] + (c + 0.5) * RES
        self.Y = self.o[1] + (r + 0.5) * RES
        cs, sn = math.cos(yaw0), math.sin(yaw0)
        U = (self.X - x0) * cs + (self.Y - y0) * sn
        V = -(self.X - x0) * sn + (self.Y - y0) * cs
        self.box = (U >= door_m) & (U <= door_m + depth) & (V >= lateral_m - width / 2) & (V <= lateral_m + width / 2)
        k = 2                                                    # coverage cells every 0.2 m
        sel = self.box & (r % k == 0) & (c % k == 0)
        self.rc = np.stack(np.nonzero(sel), 1)
        self.P = np.stack([self.X[sel], self.Y[sel]], 1)
        self.seen = np.zeros(len(self.P), int)
        self.cam, self.rejected = [], []

    # ------------------------------------------------------------------ grid
    def cell(self, xy):
        xy = np.asarray(xy, float)
        c = np.floor((xy[..., 0] - self.o[0]) / RES).astype(int)
        r = np.floor((xy[..., 1] - self.o[1]) / RES).astype(int)
        return r, c

    def inside(self, r, c):
        return (r >= 0) & (r < self.N) & (c >= 0) & (c < self.N)

    def scan(self, xy, lidar, max_free=6.0):
        """Mark free floor out to the nearest LiDAR point in 360 bins around xy, and the LiDAR points as occupied."""
        if lidar is not None and lidar.get() is None:
            return                                   # real dog: no fresh LiDAR map, nothing to add (mock: no LiDAR)
        nb = 360
        angs = np.linspace(-math.pi, math.pi, nb, endpoint=False)
        rng = lidar.ranges(np.asarray(xy, float), angs, math.pi / nb * 1.5) if lidar is not None else np.full(nb, np.inf)
        rng = np.where(np.isfinite(rng), rng, max_free)
        D = np.hypot(self.X - xy[0], self.Y - xy[1])
        near = D < R_MAX + 0.5
        B = np.arctan2(self.Y[near] - xy[1], self.X[near] - xy[0])
        k = np.rint((B + math.pi) / (2 * math.pi) * nb).astype(int) % nb
        f = np.zeros_like(near)
        f[near] = D[near] < rng[k] - 0.15
        self.free |= f
        if lidar is not None and lidar.pts is not None and len(lidar.pts):
            r, c = self.cell(lidar.pts)
            m = self.inside(r, c)
            self.occ[r[m], c[m]] = True
        self.free &= ~self.occ

    def known(self):
        return self.free[self.rc[:, 0], self.rc[:, 1]]

    def covered(self):
        return self.seen >= LOOKS

    def searchable(self):
        """Coverage cells not known to hold an obstacle: known free floor and cells the LiDAR has not reached."""
        return ~self.occ[self.rc[:, 0], self.rc[:, 1]]

    def covered_frac(self):
        sa = self.searchable()
        return float((self.covered() & sa).sum() / max(sa.sum(), 1))

    # ------------------------------------------------------------------ camera frames
    def _fan(self, xy, yaw, hf, lidar, nr=48):
        angs = yaw + np.linspace(-hf, hf, nr)
        rng = lidar.ranges(np.asarray(xy, float), angs, hf / nr) if lidar is not None else np.full(nr, np.inf)
        return np.where(np.isfinite(rng), rng, R_MAX)

    def frame(self, cam_xy, cam_yaw, hfov_deg, lidar):
        hf = math.radians(hfov_deg) / 2
        rng = self._fan(cam_xy, cam_yaw, hf, lidar)
        D = self.P - cam_xy
        dist = np.hypot(D[:, 0], D[:, 1])
        brg = wrap(np.arctan2(D[:, 1], D[:, 0]) - cam_yaw)
        k = np.clip(np.rint((brg + hf) / (2 * hf) * (len(rng) - 1)).astype(int), 0, len(rng) - 1)
        vis = (np.abs(brg) < hf) & (dist > R_MIN) & (dist < R_MAX) & (dist < rng[k] - 0.2)
        self.seen[vis] += 1
        self.cam.append((float(cam_xy[0]), float(cam_xy[1]), float(cam_yaw)))

    # ------------------------------------------------------------------ candidates
    def _raycast(self, origin, angs, max_m=R_MAX):
        ts = np.arange(RES / 2, max_m, RES / 2)
        px = origin[0] + np.cos(angs)[:, None] * ts[None]
        py = origin[1] + np.sin(angs)[:, None] * ts[None]
        r, c = self.cell(np.stack([px, py], -1))
        ok = self.inside(r, c)
        hit = np.ones_like(ok)
        hit[ok] = self.occ[r[ok], c[ok]]
        first = np.where(hit.any(1), hit.argmax(1), len(ts) - 1)
        return ts[first]

    def viewpoints(self, clear=0.6):
        dist = ndimage.distance_transform_edt(~self.occ) * RES
        step = int(round(VIEW_SPACING / RES))
        r, c = np.mgrid[0:self.N, 0:self.N]
        ok = self.box & self.free & (dist >= clear) & (r % step == 0) & (c % step == 0)
        V = np.stack([self.X[ok], self.Y[ok]], 1)
        if len(V) > MAX_CAND:
            pick, dmin = [0], np.linalg.norm(V - V[0], axis=1)
            while len(pick) < MAX_CAND:
                j = int(np.argmax(dmin))
                pick.append(j)
                dmin = np.minimum(dmin, np.linalg.norm(V - V[j], axis=1))
            V = V[pick]
        return V

    def candidates(self, pose, hfov_deg):
        """[(x, y, heading, newly covered cells per second)] for every viewpoint (and here) and 16 headings."""
        unseen = (~self.covered()) & self.searchable()
        if unseen.sum() < MIN_NEW:
            return []
        U = self.P[unseen]
        here = np.asarray(pose[:2], float)
        hf = math.radians(hfov_deg) / 2
        H = np.linspace(-math.pi, math.pi, 16, endpoint=False)
        nr = 120
        angs = np.linspace(-math.pi, math.pi, nr, endpoint=False)
        out = []
        for v in [here] + list(self.viewpoints()):
            rng = self._raycast(v, angs)
            D = U - v
            dist = np.hypot(D[:, 0], D[:, 1])
            b = np.arctan2(D[:, 1], D[:, 0])
            k = np.rint((b + math.pi) / (2 * math.pi) * nr).astype(int) % nr
            vis = (dist < rng[k] - 0.2) & (dist < R_MAX) & (dist > R_MIN)
            if vis.sum() < MIN_NEW:
                continue
            bv = b[vis]
            travel = 1.3 * float(np.linalg.norm(v - here)) / SPEED
            for h in H:
                new = int((np.abs(wrap(bv - h)) < hf * 0.9).sum())
                if new >= MIN_NEW:
                    t = travel + abs(wrap(h - pose[2])) / WZ + 1.0
                    out.append((float(v[0]), float(v[1]), float(h), new / t))
        return out

    def best(self, pose, hfov_deg, exclude=()):
        """The candidate with the most newly covered cells per second; candidates within 0.3 m and 0.4 rad of an
        excluded (x, y, heading) are skipped."""
        C = [c for c in self.candidates(pose, hfov_deg)
             if not any(math.hypot(c[0] - e[0], c[1] - e[1]) < 0.3 and abs(wrap(c[2] - e[2])) < 0.4 for e in exclude)]
        if not C:
            return None
        return self.clip(pose, max(C, key=lambda t: t[3])[:3])

    def grounded(self, pose, goal, hfov_deg):
        """The coverage candidate nearest the model's subgoal among those scoring at least half the best."""
        C = self.candidates(pose, hfov_deg)
        if not C:
            return None
        A = np.array(C)
        A = A[A[:, 3] >= 0.5 * A[:, 3].max()]
        d = np.hypot(A[:, 0] - goal[0], A[:, 1] - goal[1]) + 0.7 * np.abs(wrap(A[:, 2] - goal[2]))
        return self.clip(pose, tuple(A[int(np.argmin(d)), :3]))

    @staticmethod
    def clip(pose, goal, max_len=3.0):
        d = np.asarray(goal[:2]) - np.asarray(pose[:2])
        L = float(np.hypot(*d))
        if L <= max_len:
            return tuple(float(v) for v in goal)
        p = np.asarray(pose[:2]) + d / L * max_len
        return float(p[0]), float(p[1]), float(math.atan2(d[1], d[0]))

    # ------------------------------------------------------------------ model inputs
    def state(self, prev, n):
        s = np.zeros(10, np.float32)                 # bsim/learned.py state_vec for the dog, with memory
        s[0] = 1.0
        s[2:7] = prev
        s[7] = self.covered_frac()
        s[8] = min(n, 24) / 24.0
        return s

    def bev(self, x, y, yaw):
        v, u = np.mgrid[0:IMG_H, 0:IMG_W]
        fx = (IMG_H / 2 - v - 0.5) * BEV_RES
        fy = (IMG_W / 2 - u - 0.5) * BEV_RES
        c, s = math.cos(yaw), math.sin(yaw)
        X = np.stack([x + c * fx - s * fy, y + s * fx + c * fy], -1)
        r, cc = self.cell(X)
        ok = self.inside(r, cc)
        r, cc = np.clip(r, 0, self.N - 1), np.clip(cc, 0, self.N - 1)
        free = ok & self.free[r, cc]
        img = np.zeros((IMG_H, IMG_W, 3), np.uint8)
        img[free] = (110, 110, 110)
        room = free & self.box[r, cc]
        img[room] = (235, 140, 30)
        seen = np.zeros((self.N // 2 + 2, self.N // 2 + 2), bool)
        cov = self.covered()
        seen[self.rc[cov, 0] // 2, self.rc[cov, 1] // 2] = True
        img[room & seen[r // 2, cc // 2]] = (40, 170, 70)

        def dots(P, color, rad):
            if not len(P):
                return
            d = np.asarray(P, float)[:, :2] - (x, y)
            f, l_ = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
            vv, uu = np.rint(IMG_H / 2 - f / BEV_RES).astype(int), np.rint(IMG_W / 2 - l_ / BEV_RES).astype(int)
            for a in range(-rad, rad + 1):
                for b in range(-rad, rad + 1):
                    q, w = vv + a, uu + b
                    m = (q >= 0) & (q < IMG_H) & (w >= 0) & (w < IMG_W)
                    img[q[m], w[m]] = color
        dots(self.cam[::3], (60, 90, 235), 1)
        dots(self.rejected, (220, 20, 20), 4)
        for a in range(12):
            w = a // 2
            img[IMG_H // 2 - 6 + a, IMG_W // 2 - w:IMG_W // 2 + w + 1] = 255
        return img
