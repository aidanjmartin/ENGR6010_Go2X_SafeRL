"""Decision latency of the learned method on real Go2 frames, with OWLv2 and the model server loaded together.

    building_sim/results/hybrid/gpu_guard.sh LOG .venv/bin/python phase2/latency_test.py <camera.mp4> [--n 20]

Measures, on frames of a recorded Go2 X camera video (1280 x 720): OWLv2 per frame (OwlPinner.boxes, "a blue chair"),
one SmolVLA subgoal request (camera crop and memory image) and one Qwen3-VL-2B yes/no question, each --n times,
plus the GPU memory of every process (nvidia-smi). Writes building_sim/results/phase2/latency.json.
"""
import argparse
import json
import subprocess
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_dog_vla as rv  # noqa: E402
import p2learned as pl  # noqa: E402


def stats(v):
    v = np.asarray(v) * 1000
    return {"median_ms": round(float(np.median(v)), 1), "p90_ms": round(float(np.percentile(v, 90)), 1),
            "max_ms": round(float(v.max()), 1), "n": len(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--port", type=int, default=6051)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    frames = []
    while len(frames) < a.n:
        ok, bgr = cap.read()
        if not ok:
            break
        for _ in range(5):
            cap.read()
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    from perception.pins import OwlPinner
    P = OwlPinner()
    P.boxes(frames[0], "blue chair")
    t_owl, t_sub, t_q, srv_sub, srv_q = [], [], [], [], []
    for f in frames:
        t = time.perf_counter()
        P.boxes(f, "blue chair")
        t_owl.append(time.perf_counter() - t)
    conn = Client(("127.0.0.1", a.port), authkey=b"aeb-vla")
    mem = pl.LidarMemory((0.0, 0.0, 0.0), 5.0, 4.0, 0.5, 0.0)
    for k, f in enumerate(frames):
        img = rv.to_policy_image(f, 74.9)
        bev = mem.bev(0.0, 0.0, 0.0)
        t = time.perf_counter()
        conn.send({"op": "subgoal", "kind": "subgoal", "image": img.tobytes(), "bev": bev.tobytes(), "h": 240, "w": 320,
                   "state": [float(v) for v in mem.state(np.zeros(5), k)], "task": "Search the room for the red chair."})
        r = conn.recv()
        t_sub.append(time.perf_counter() - t)
        srv_sub.append(r["s"])
        q = np.ascontiguousarray(cv2.resize(f, (640, 360)))
        cv2.rectangle(q, (250, 80), (420, 330), (0, 255, 0), 3)
        t = time.perf_counter()
        conn.send({"op": "ask_image", "image": q.tobytes(), "h": 360, "w": 640, "n": 4,
                   "text": "Look at the chair inside the green rectangle. Is this the blue chair next to the red toolbox? Answer yes or no."})
        r = conn.recv()
        t_q.append(time.perf_counter() - t)
        srv_q.append(r["s"])
    smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    tot = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    out = {"video": a.video, "frame_shape": list(frames[0].shape), "owl_per_frame": stats(t_owl),
           "subgoal_request": stats(t_sub), "subgoal_server": stats(srv_sub), "qwen_request": stats(t_q),
           "qwen_server": stats(srv_q), "gpu_processes": smi, "gpu_used_total": tot,
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(json.dumps(out, indent=1))
    (HERE.parent / "building_sim/results/phase2/latency.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
