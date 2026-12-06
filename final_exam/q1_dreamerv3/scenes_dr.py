"""Domain-randomized scenes for DreamerV3 training on the Go2 X navigation task.

Three scene families, drawn at every reset so the world model sees varied obstacle geometry instead of one room:

- clutter:  the Phase 1 room (go2x.sim.scene.sample_scene): a 4-8 m rectangle with 2-6 boxes and cylinders.
- corridor: a long, narrow room (6-10 m by 1.5-2.4 m) with baffles that stick out from alternating side walls,
            so the dog has to weave.
- turn:     an L-shaped corridor: a rectangular room whose inner corner is filled by one large box. The start is
            on one arm and the goal on the other, so the goal is behind a wall at the start.

Every scene uses the existing Scene class (rectangle walls, oriented boxes, cylinders), so collision checks, the
LiDAR raycast and the reachability check are the Phase 1 code, unchanged.
"""
import numpy as np

from go2x.sim.scene import Scene, sample_scene

FAMILIES = ("clutter", "corridor", "turn")


def _corridor(rng, radius, clearance):
    margin = radius + clearance
    length = rng.uniform(6.0, 10.0)
    width = rng.uniform(1.5, 2.4)
    sx, gx = margin + 0.1, length - margin - 0.1
    if rng.random() < 0.5:
        sx, gx = gx, sx
    start = np.array([sx, rng.uniform(margin, width - margin), rng.uniform(-np.pi, np.pi)])
    goal = np.array([gx, rng.uniform(margin, width - margin)])
    boxes = []
    n = rng.integers(1, 4)
    xs = np.sort(rng.uniform(1.5, length - 1.5, n))
    for i, x in enumerate(xs):
        depth = rng.uniform(0.3, 0.45) * width      # how far the baffle reaches into the corridor
        hx = rng.uniform(0.1, 0.25)
        side = (i + rng.integers(2)) % 2             # alternate walls, random phase
        cy = depth / 2 if side == 0 else width - depth / 2
        boxes.append((x, cy, 0.0, hx, depth / 2))
    return Scene(length, width, boxes=np.array(boxes).reshape(-1, 5), start=start, goal=goal)


def _turn(rng, radius, clearance):
    margin = radius + clearance
    w, d = rng.uniform(4.0, 7.0, 2)
    arm = rng.uniform(1.4, 2.0)                      # corridor width of both arms
    # the filler box covers [arm, w] x [arm, d]: free space is the L along the x = 0 and y = 0 walls
    hx, hy = (w - arm) / 2, (d - arm) / 2
    filler = (arm + hx, arm + hy, 0.0, hx, hy)
    start = np.array([w - margin - 0.2, rng.uniform(margin, arm - margin), rng.uniform(-np.pi, np.pi)])
    goal = np.array([rng.uniform(margin, arm - margin), d - margin - 0.2])
    if rng.random() < 0.5:                           # either direction around the corner
        start, goal = np.array([goal[0], goal[1], rng.uniform(-np.pi, np.pi)]), start[:2].copy()
    cyl = []
    if rng.random() < 0.5:                           # sometimes a post at the corner
        cyl.append((rng.uniform(0.5, arm - 0.5), rng.uniform(0.5, arm - 0.5), rng.uniform(0.08, 0.15)))
    return Scene(w, d, cylinders=np.array(cyl).reshape(-1, 3), boxes=np.array([filler]), start=start, goal=goal)


def sample_scene_dr(rng, scene_cfg, radius, weights=(0.5, 0.3, 0.2)):
    """Draw a family by weight, then a reachable scene from it. Returns (scene, family)."""
    family = FAMILIES[rng.choice(len(FAMILIES), p=np.asarray(weights) / np.sum(weights))]
    if family == "clutter":
        return sample_scene(rng, scene_cfg, radius), family
    make = _corridor if family == "corridor" else _turn
    for _ in range(200):
        scene = make(rng, radius, scene_cfg["clearance"])
        start_ok = not scene.collides(scene.start[:2], radius + 0.05)[0]
        goal_ok = not scene.collides(scene.goal, radius + 0.05)[0]
        if start_ok and goal_ok and scene.reachable(radius, scene_cfg["grid_resolution"]):
            return scene, family
    return sample_scene(rng, scene_cfg, radius), "clutter"  # fallback, never expected
