"""Gazebo Harmonic camera server for track C: renders the Go2 X front camera at any pose on an AEB floor.

The world is the tourbot floor world (tourbot_sim/worlds/aeb_level<n>.sdf, read only) plus lights, a ceiling,
the dog's front camera (90 deg horizontal field of view, 0.35 m above the floor, 0.30 m ahead of the body center),
and a pool of chair models (the gazebo_videos chair: seat and back boxes, red / blue / gray) parked under the
floor. Gazebo runs paused, headless (EGL), in its own transport partition; each render sets the chair and camera
poses with one set_pose_vector call, steps once, and waits for the new image.

Run with the system Python after `source /opt/ros/jazzy/setup.bash` (gz.msgs10 and gz.transport13 come from the
ROS vendor packages).
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bsim import maps  # noqa: E402
from bsim.maps import CFG  # noqa: E402

from gz.msgs10.boolean_pb2 import Boolean  # noqa: E402
from gz.msgs10.image_pb2 import Image  # noqa: E402
from gz.msgs10.pose_v_pb2 import Pose_V  # noqa: E402
from gz.msgs10.world_control_pb2 import WorldControl  # noqa: E402
from gz.transport13 import Node  # noqa: E402

TOUR = Path(CFG["tourbot_sim"])
COLORS = {"red": "0.80 0.10 0.10 1", "blue": "0.15 0.30 0.85 1", "gray": "0.45 0.45 0.48 1"}
POOL = [("red", 2), ("blue", 4), ("gray", 4)]
CAM_FWD = 0.30
W, H = int(os.environ.get("VLA_W", 320)), int(os.environ.get("VLA_H", 240))


def chair_model(name, color):
    c = COLORS[color]
    mat = f"<material><ambient>{c}</ambient><diffuse>{c}</diffuse><specular>0.1 0.1 0.1 1</specular></material>"
    parts = [("seat", "0 0 0.225 0 0 0", "0.46 0.46 0.45"), ("back", "-0.20 0 0.67 0 0 0", "0.06 0.46 0.44")]
    vis = "".join(f"<visual name='{n}_v'><pose>{p}</pose><geometry><box><size>{s}</size></box></geometry>{mat}</visual>"
                  for n, p, s in parts)
    return f"<model name='{name}'><static>true</static><pose>0 0 -5 0 0 0</pose><link name='link'>{vis}</link></model>\n"


def build_world(n):
    txt = (TOUR / f"worlds/aeb_level{n}.sdf").read_text()
    head, tail = txt.rsplit("</world>", 1)
    head = head.replace("<max_step_size>0.003</max_step_size>", "<max_step_size>0.0333333</max_step_size>")
    head = head.replace("<plugin name='gz::sim::systems::Contact' filename='gz-sim-contact-system'/>", "")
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
    hfov = math.radians(CFG["dog"]["camera"]["hfov_deg"])
    extra += (f"<model name='dog_cam'><static>true</static><pose>0 0 -5 0 0 0</pose><link name='l'>"
              f"<sensor name='cam' type='camera'><update_rate>60</update_rate><always_on>1</always_on><topic>/vla/dog_cam</topic>"
              f"<camera><horizontal_fov>{hfov:.4f}</horizontal_fov><image><width>{W}</width><height>{H}</height><format>R8G8B8</format></image>"
              f"<clip><near>0.05</near><far>40</far></clip></camera></sensor></link></model>\n")
    for color, k in POOL:
        for i in range(k):
            extra += chair_model(f"chair_{color}{i}", color)
    out = Path.home() / "vla_worlds" / f"vla_f{n}_{W}x{H}.sdf"
    out.parent.mkdir(exist_ok=True)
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
        self.part = f"vla_{n}_{os.getpid()}"
        os.environ["GZ_PARTITION"] = self.part
        self.node = Node()
        self.img = None
        self.node.subscribe(Image, "/vla/dog_cam", self._cb)
        sdf = build_world(n)
        self.log = open(Path.home() / "vla_worlds" / f"gz_{self.part}.log", "w")
        self.proc = subprocess.Popen(["gz", "sim", "-s", "--headless-rendering", str(sdf)],
                                     env=dict(os.environ, GZ_PARTITION=self.part), stdout=self.log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        import atexit
        import signal
        atexit.register(self.close)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))   # run atexit (stop Gazebo) when killed
        for _ in range(240):
            if any("set_pose_vector" in s for s in self.node.service_list()):
                break
            time.sleep(0.5)
        time.sleep(2.0)
        self.scene = []
        self.render(0, 0, 0)                               # warm up the camera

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

    def set_chairs(self, chairs):
        """chairs: list of {"xy", "color"} (bsim.mission.World.chairs[floor]); unused pool models stay parked."""
        used = {c: 0 for c, _ in POOL}
        self.scene = []
        for i, ch in enumerate(chairs):
            col = ch["color"]
            if used[col] >= dict(POOL)[col]:
                continue
            self.scene.append((f"chair_{col}{used[col]}", ch["xy"][0], ch["xy"][1], 0.0, (i * 1.7 + 0.4) % (2 * math.pi)))
            used[col] += 1
        self.parked = [(f"chair_{c}{i}", 0, 0, -5, 0) for c, k in POOL for i in range(used[c], k)]

    def render(self, x, y, yaw):
        """Front camera image (H x W x 3 uint8) for the dog body at (x, y, yaw)."""
        pv = Pose_V()
        h = CFG["dog"]["camera"]["height_m"]
        _pose(pv, "dog_cam", x + CAM_FWD * math.cos(yaw), y + CAM_FWD * math.sin(yaw), h, yaw)
        for s in self.scene + getattr(self, "parked", []):
            _pose(pv, *s)
        for _ in range(5):
            ok, rep = self.node.request(f"/world/{self.world}/set_pose_vector", pv, Pose_V, Boolean, 5000)
            if ok and rep.data:
                break
        else:
            raise RuntimeError("set_pose_vector failed")
        # step twice and keep the second image: the first can still show the previous pose
        for _ in range(2):
            before = self.img[0] if self.img else -1
            wc = WorldControl()
            wc.multi_step = 1
            wc.pause = True
            self.node.request(f"/world/{self.world}/control", wc, WorldControl, Boolean, 5000)
            t0 = time.time()
            while time.time() - t0 < 10:
                if self.img and self.img[0] > before:
                    break
                time.sleep(0.001)
            else:
                raise RuntimeError("no image")
        return np.frombuffer(self.img[3], np.uint8).reshape(self.img[2], self.img[1], 3).copy()


if __name__ == "__main__":                                  # speed test: python3 gzcam.py 1
    import cv2
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    cam = GzCam(n)
    fl = maps.floor(n)
    rm = next(r for r in fl.target_rooms() if r["id"] == ("127" if n == 1 else fl.target_rooms()[0]["id"]))
    p = rm["doors"][0]["inside"]
    cam.set_chairs([{"xy": rm["snap"], "color": "red"}, {"xy": rm["snap"] + np.array([1.2, 0.5]), "color": "blue"}])
    t0 = time.time()
    for k in range(60):
        im = cam.render(p[0], p[1], math.atan2(*(rm["snap"] - p)[::-1]) + 0.05 * k)
        if k == 0:
            cv2.imwrite(str(Path.home() / "vla_worlds" / "test0.jpg"), im[:, :, ::-1])
    print("fps", round(60 / (time.time() - t0), 1), im.shape)
    cv2.imwrite(str(Path.home() / "vla_worlds" / "test.jpg"), im[:, :, ::-1])
    cam.close()
