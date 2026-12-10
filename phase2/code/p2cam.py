"""Gazebo Harmonic render server for the Phase 2 search study: the Go2 X front camera at any pose on an AEB floor.

Copy of building_sim/vla/hcam.py (read only) with the dog camera only, the real Go2 X front camera's measured
horizontal view (74.9 degrees, real/camera_hfov.json) and image shape (16:9, rendered at 640 x 360), and a pool of
Phase 2 objects parked under the floor:

  blue chair   0.46 x 0.46 m: a 0.07 m blue seat at 0.43 to 0.50 m, a blue back to 0.93 m, four dark legs, 4 of them
  toolbox      0.55 x 0.30 x 0.30 m red body with a 0.05 m black lid (a red Milwaukee toolbox), 1
  cabinet      0.90 x 0.75 x 1.80 m gray box with a darker front panel (a vending machine), 2
  table        1.50 x 0.75 x 0.75 m: a top and a closed body (a table that hides what is behind it), 2

Gazebo runs paused and headless (EGL) in its own transport partition; each render sets every pose with one
set_pose_vector call, steps once, and waits for the new image (the second one, as hcam.py does).

    source /opt/ros/jazzy/setup.bash
    python3 phase2/p2cam.py FLOOR PORT          # serve
    python3 phase2/p2cam.py test FLOOR          # render speed and a test image

Request {"x", "y", "yaw", "objects": [(kind, x, y, yaw), ...]} -> {"image": bytes (H x W x 3, RGB)}.
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

TEAM = Path(os.environ.get("TEAM_DIR", Path.home() / "Go2X_Tello_Team"))
sys.path.insert(0, str(TEAM / "building_sim"))
from bsim import maps  # noqa: E402
from bsim.maps import CFG  # noqa: E402

from gz.msgs10.boolean_pb2 import Boolean  # noqa: E402
from gz.msgs10.image_pb2 import Image  # noqa: E402
from gz.msgs10.pose_v_pb2 import Pose_V  # noqa: E402
from gz.msgs10.world_control_pb2 import WorldControl  # noqa: E402
from gz.transport13 import Node  # noqa: E402

TOUR = Path(CFG["tourbot_sim"])
HFOV_DEG = 74.9
CAM_FWD, CAM_H = 0.30, CFG["dog"]["camera"]["height_m"]
W, H = int(os.environ.get("P2_W", 640)), int(os.environ.get("P2_H", 360))
POOL = [("chair", 4), ("toolbox", 1), ("cabinet", 2), ("table", 2)]
WORK = TEAM / "building_sim/results/phase2/work/worlds"


def _mat(c):
    return f"<material><ambient>{c}</ambient><diffuse>{c}</diffuse><specular>0.1 0.1 0.1 1</specular></material>"


def _model(name, parts):
    vis = "".join(f"<visual name='v{i}'><pose>{p}</pose><geometry><box><size>{s}</size></box></geometry>{_mat(c)}</visual>"
                  for i, (p, s, c) in enumerate(parts))
    return f"<model name='{name}'><static>true</static><pose>0 0 -5 0 0 0</pose><link name='link'>{vis}</link></model>\n"


BLUE, RED, BLACK = "0.15 0.30 0.85 1", "0.78 0.08 0.08 1", "0.06 0.06 0.06 1"
GRAY, DARK, WOOD = "0.55 0.56 0.58 1", "0.25 0.27 0.30 1", "0.55 0.40 0.25 1"
PARTS = {
    "chair": [("0 0 0.465 0 0 0", "0.46 0.46 0.07", BLUE), ("-0.21 0 0.73 0 -0.08 0", "0.05 0.44 0.40", BLUE),
              ("-0.21 0 0.49 0 0 0", "0.03 0.08 0.10", DARK)]
             + [(f"{sx * 0.19} {sy * 0.19} 0.215 0 0 0", "0.035 0.035 0.43", DARK) for sx in (-1, 1) for sy in (-1, 1)],
    "toolbox": [("0 0 0.15 0 0 0", "0.55 0.30 0.30", RED), ("0 0 0.325 0 0 0", "0.55 0.30 0.05", BLACK)],
    "cabinet": [("0 0 0.90 0 0 0", "0.75 0.90 1.80", GRAY), ("0.38 0 1.05 0 0 0", "0.02 0.70 1.20", DARK)],
    "table": [("0 0 0.73 0 0 0", "1.50 0.75 0.04", WOOD), ("0 0 0.355 0 0 0", "1.40 0.65 0.71", DARK)],
}
# footprints (length along the model's x, width along y): the scene generator and the simulated LiDAR use these
FOOT = {"chair": (0.46, 0.46), "toolbox": (0.55, 0.30), "cabinet": (0.75, 0.90), "table": (1.50, 0.75)}


def build_world(n):
    txt = (TOUR / f"worlds/aeb_level{n}.sdf").read_text()
    head, tail = txt.rsplit("</world>", 1)
    head = head.replace("<max_step_size>0.003</max_step_size>", "<max_step_size>0.0333333</max_step_size>")
    head = head.replace("<plugin name='gz::sim::systems::Contact' filename='gz-sim-contact-system'/>", "")
    head = re.sub(r"<real_time_factor>[^<]*</real_time_factor>", "<real_time_factor>0</real_time_factor>", head)
    head = re.sub(r"<real_time_update_rate>[^<]*</real_time_update_rate>", "<real_time_update_rate>0</real_time_update_rate>", head)
    head = head.replace("<ambient>1 1 1 1</ambient>", "<ambient>0.55 0.55 0.58 1</ambient>")
    extra = "<plugin name='gz::sim::systems::Sensors' filename='gz-sim-sensors-system'><render_engine>ogre2</render_engine></plugin>\n"
    extra += ("<light type='directional' name='sun'><cast_shadows>false</cast_shadows><pose>0 0 30 0 0 0</pose>"
              "<diffuse>0.75 0.75 0.72 1</diffuse><specular>0.1 0.1 0.1 1</specular><direction>-0.35 0.25 -0.9</direction></light>\n")
    fl = maps.floor(n)
    x0, y0 = fl.origin
    sx, sy = fl.W * fl.res, fl.H * fl.res
    c = "0.86 0.86 0.84 1"
    extra += (f"<model name='ceiling'><static>true</static><pose>{x0 + sx / 2:.2f} {y0 + sy / 2:.2f} 2.62 0 0 0</pose><link name='l'>"
              f"<visual name='v'><cast_shadows>false</cast_shadows><geometry><box><size>{sx:.1f} {sy:.1f} 0.04</size></box></geometry>"
              f"<material><ambient>{c}</ambient><diffuse>{c}</diffuse></material></visual></link></model>\n")
    extra += (f"<model name='dog_cam'><static>true</static><pose>0 0 -5 0 0 0</pose><link name='l'>"
              f"<sensor name='cam' type='camera'><update_rate>60</update_rate><always_on>1</always_on><topic>/p2/dog_cam</topic>"
              f"<camera><horizontal_fov>{math.radians(HFOV_DEG):.4f}</horizontal_fov><image><width>{W}</width><height>{H}</height>"
              f"<format>R8G8B8</format></image><clip><near>0.05</near><far>40</far></clip></camera></sensor></link></model>\n")
    for kind, k in POOL:
        for i in range(k):
            extra += _model(f"{kind}{i}", PARTS[kind])
    WORK.mkdir(parents=True, exist_ok=True)
    out = WORK / f"p2_f{n}_{os.getpid()}.sdf"
    out.write_text(head + extra + "</world>" + tail)
    return out


def _pose(pv, name, x, y, z, yaw):
    p = pv.pose.add()
    p.name = name
    p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
    p.orientation.z, p.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)


class GzCam:
    def __init__(self, n):
        self.n = n
        self.world = f"aeb_level{n}"
        self.part = f"p2_{n}_{os.getpid()}"
        os.environ["GZ_PARTITION"] = self.part
        self.node = Node()
        self.img = None
        self.node.subscribe(Image, "/p2/dog_cam", self._cb)
        sdf = build_world(n)
        self.log = open(WORK / f"gz_{self.part}.log", "w")
        self.proc = subprocess.Popen(["gz", "sim", "-s", "--headless-rendering", str(sdf)],
                                     env=dict(os.environ, GZ_PARTITION=self.part), stdout=self.log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        import atexit
        import signal
        atexit.register(self.close)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
        for _ in range(240):
            if any("set_pose_vector" in s for s in self.node.service_list()):
                break
            time.sleep(0.5)
        time.sleep(2.0)
        self.scene, self.parked = [], [(f"{k}{i}", 0, 0, -5, 0) for k, m in POOL for i in range(m)]
        self.render(0, 0, 0)

    def _cb(self, msg):
        self.img = (msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9, msg.width, msg.height, msg.data)

    def close(self):
        if self.proc.poll() is not None:
            return
        try:
            os.killpg(self.proc.pid, 15)
        except OSError:
            self.proc.terminate()
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.proc.kill()

    def set_objects(self, objects):
        """objects: [(kind, x, y, yaw)]; unused pool models stay parked under the floor."""
        used = {k: 0 for k, _ in POOL}
        cap = dict(POOL)
        self.scene = []
        for kind, x, y, yaw in objects:
            if used[kind] >= cap[kind]:
                raise ValueError(f"more than {cap[kind]} {kind} models")
            self.scene.append((f"{kind}{used[kind]}", x, y, 0.0, yaw))
            used[kind] += 1
        self.parked = [(f"{k}{i}", 0, 0, -5, 0) for k, m in POOL for i in range(used[k], m)]

    def render(self, x, y, yaw):
        pv = Pose_V()
        _pose(pv, "dog_cam", x + CAM_FWD * math.cos(yaw), y + CAM_FWD * math.sin(yaw), CAM_H, yaw)
        for s in self.scene + self.parked:
            _pose(pv, *s)
        for _ in range(20):
            ok, rep = self.node.request(f"/world/{self.world}/set_pose_vector", pv, Pose_V, Boolean, 250)
            if ok and rep.data:
                break
        else:
            raise RuntimeError("set_pose_vector failed")
        for _ in range(2):                                   # keep the second image: the first can show the old pose
            before = self.img[0] if self.img else -1
            for _ in range(20):
                wc = WorldControl()
                wc.multi_step = 1
                wc.pause = True
                self.node.request(f"/world/{self.world}/control", wc, WorldControl, Boolean, 250)
                t0 = time.time()
                while time.time() - t0 < 0.5:
                    if self.img and self.img[0] > before:
                        break
                    time.sleep(0.0005)
                else:
                    continue
                break
            else:
                raise RuntimeError("no image")
        i = self.img
        return np.frombuffer(i[3], np.uint8).reshape(i[2], i[1], 3).copy()


def serve(n, port):
    import threading
    from multiprocessing.connection import Listener
    cam = GzCam(n)
    lock = threading.Lock()

    def client(conn):
        with conn:
            while True:
                try:
                    r = conn.recv()
                except (EOFError, OSError):
                    return
                with lock:
                    try:
                        cam.set_objects(r["objects"])
                        out = {"image": cam.render(r["x"], r["y"], r["yaw"]).tobytes(), "h": H, "w": W}
                    except Exception as e:  # noqa: BLE001
                        out = {"error": repr(e)}
                conn.send(out)
    with Listener(("127.0.0.1", port), authkey=b"aeb-vla") as L:
        print("listening", port, flush=True)
        while True:
            try:
                c = L.accept()
            except (EOFError, OSError, Exception) as e:  # noqa: BLE001  a failed handshake must not stop the server
                print("accept failed:", repr(e), flush=True)
                continue
            threading.Thread(target=client, args=(c,), daemon=True).start()


if __name__ == "__main__":
    if sys.argv[1] == "test":
        import cv2
        n = int(sys.argv[2])
        cam = GzCam(n)
        fl = maps.floor(n)
        rm = fl.target_rooms()[3]
        p = rm["doors"][0]["inside"]
        s = np.asarray(rm["snap"], float)
        yaw = math.atan2(*(s - p)[::-1])
        u = (s - p) / np.linalg.norm(s - p)
        v = np.array([-u[1], u[0]])
        cam.set_objects([("chair", *(s + 0.6 * v), 0.3), ("toolbox", *(s), 0.0), ("chair", *(s - 1.5 * v), 1.0),
                         ("cabinet", *(s + 1.5 * u + 1.0 * v), yaw), ("table", *(s + 1.5 * u - 1.2 * v), yaw)])
        t0 = time.time()
        for _ in range(20):
            im = cam.render(p[0], p[1], yaw)
        print("fps", round(20 / (time.time() - t0), 1), im.shape, flush=True)
        WORK.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(WORK.parent / "test_render.png"), im[:, :, ::-1])
        cam.close()
    else:
        serve(int(sys.argv[1]), int(sys.argv[2]))
