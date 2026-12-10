"""Geometry of a Phase 2 scene: object footprints, the occupancy they add to an AEB floor, line of sight.

An object is (kind, x, y, yaw) with the footprint of p2cam.FOOT (length along its own x, width along its y). Every
object blocks the simulated LiDAR (all reach into the 0.2 to 0.8 m band above the floor) and the dog's body. For the
camera's line of sight only cabinets and tables count as occluders (chairs and the toolbox are low and open).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

TEAM = Path(os.environ.get("TEAM_DIR", Path.home() / "Go2X_Tello_Team"))
sys.path.insert(0, str(TEAM / "building_sim"))
from bsim import maps  # noqa: E402
from bsim.maps import raycast  # noqa: E402

FOOT = {"chair": (0.46, 0.46), "toolbox": (0.55, 0.30), "cabinet": (0.75, 0.90), "table": (1.50, 0.75)}
OCCLUDERS = ("cabinet", "table")
HFOV_DEG = 74.9
CAM_FWD = 0.30
VIEW_MAX_M = 8.0          # farther than this an object does not count as visible from the start


def rect_dist(px, py, obj):
    """Distance from points to an object's footprint (0 inside)."""
    kind, x, y, yaw = obj[:4]
    L, W = FOOT[kind]
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = np.asarray(px, float) - x, np.asarray(py, float) - y
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    return np.hypot(np.maximum(np.abs(lx) - L / 2, 0), np.maximum(np.abs(ly) - W / 2, 0))


def outline(obj, n=3, shrink=0.03):
    """Points on the footprint: center, corners and edge points (n per edge), slightly inside."""
    kind, x, y, yaw = obj[:4]
    L, W = FOOT[kind]
    a, b = L / 2 - shrink, W / 2 - shrink
    t = np.linspace(-1, 1, n)
    loc = [(0.0, 0.0)] + [(a * u, b * v) for u in t for v in (-1, 1)] + [(a * u, b * v) for v in t for u in (-1, 1)]
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([(x + c * u - s * v, y + s * u + c * v) for u, v in loc])


def occ_grid(fl, objects, kinds=None, pad=0.0):
    """Boolean grid (floor shape): cells within pad of any object's footprint (of the given kinds)."""
    g = np.zeros((fl.H, fl.W), bool)
    for o in objects:
        if kinds is not None and o[0] not in kinds:
            continue
        L, W = FOOT[o[0]]
        R = math.hypot(L, W) / 2 + pad + fl.res
        r0, c0 = fl.cell(np.array([o[1] - R, o[2] - R]))
        r1, c1 = fl.cell(np.array([o[1] + R, o[2] + R]))
        rlo, rhi = sorted((int(r0), int(r1)))
        clo, chi = sorted((int(c0), int(c1)))
        rlo, clo = max(rlo, 0), max(clo, 0)
        rhi, chi = min(rhi, fl.H - 1), min(chi, fl.W - 1)
        if rhi < rlo or chi < clo:
            continue
        rr, cc = np.mgrid[rlo:rhi + 1, clo:chi + 1]
        P = fl.xy(rr.ravel(), cc.ravel())
        m = rect_dist(P[:, 0], P[:, 1], o) <= pad + 1e-9
        g[rr.ravel()[m], cc.ravel()[m]] = True
    return g


def cam_pose(start):
    x, y, yaw = start
    return np.array([x + CAM_FWD * math.cos(yaw), y + CAM_FWD * math.sin(yaw)]), yaw


def point_visible(fl, cam_xy, cam_yaw, p, extra_occ, hfov_deg=HFOV_DEG, max_m=VIEW_MAX_M, tol=0.05):
    """Line of sight from the camera to p within the horizontal view (walls and extra_occ cells block)."""
    d = np.asarray(p) - cam_xy
    dist = float(np.hypot(*d))
    if dist > max_m or dist < 1e-3:
        return False
    ang = math.atan2(d[1], d[0])
    if abs((ang - cam_yaw + math.pi) % (2 * math.pi) - math.pi) > math.radians(hfov_deg) / 2:
        return False
    rng, _ = raycast(fl, cam_xy, np.array([ang]), dist, step=fl.res * 0.25, extra_occ=extra_occ)
    return bool(not np.isfinite(rng[0]) or rng[0] >= dist - tol)


def visible_any(fl, start, obj, occluders):
    """Some part of obj's footprint is in view with a free line of sight from the start camera."""
    cam, yaw = cam_pose(start)
    occ = occ_grid(fl, occluders, OCCLUDERS) if occluders else None
    return any(point_visible(fl, cam, yaw, p, occ) for p in outline(obj))


def visible_center(fl, start, obj, occluders):
    cam, yaw = cam_pose(start)
    occ = occ_grid(fl, occluders, OCCLUDERS) if occluders else None
    return point_visible(fl, cam, yaw, np.array(obj[1:3]), occ)


def front_gap(pose, obj):
    """Distance from the dog's front point (0.35 m ahead of the body center) to the object's footprint."""
    x, y, yaw = pose
    fx, fy = x + 0.35 * math.cos(yaw), y + 0.35 * math.sin(yaw)
    return float(rect_dist(fx, fy, obj))
