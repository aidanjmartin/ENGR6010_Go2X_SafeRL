"""Rooms whose start strip is not clear: the dog's front has less than 1.2 m of free floor straight ahead (within
0.3 m of the center line) in the floor plan. Tonight's runbook requires a clear 1.2 m strip, so these rooms are left
out of the study for every method. Writes building_sim/results/phase2/start_check.json.

    ~/Go2X_Tello_Team/.venv/bin/python phase2/start_check.py
"""
import json
import math

import numpy as np

import p2world as W
from p2world import maps, raycast

ROOT = W.TEAM / "building_sim/results/phase2"
sc = [s for s in json.loads((ROOT / "scenes.json").read_text())["scenes"] if s["seed"] == 0 and s["level"] == "L0"]
out = {"rule": "front gap (body front to the nearest wall or floor-plan obstacle within 0.3 m of the start heading's "
               "center line) under 1.2 m", "rooms": {}, "excluded": []}
for s in sc:
    fl = maps.floor(s["floor"])
    x, y, yaw = s["start"]
    best = 8.0
    for off in np.linspace(-0.3, 0.3, 7):
        o = np.array([x - off * math.sin(yaw), y + off * math.cos(yaw)])
        r, _ = raycast(fl, o, np.array([yaw]), 8.0)
        best = min(best, float(r[0]) if np.isfinite(r[0]) else 8.0)
    gap = round(best - 0.35, 2)
    key = f"f{s['floor']}_{s['room']}"
    out["rooms"][key] = gap
    if gap < 1.2:
        out["excluded"].append(key)
(ROOT / "start_check.json").write_text(json.dumps(out, indent=1))
print("excluded", out["excluded"])
