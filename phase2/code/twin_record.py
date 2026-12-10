"""Digital-twin recording for the real Question 2 runs (logging only: nothing here changes what the dog does).

attach(real, out) adds two listeners to the LiDAR link (hw/go2_lidar.py make_lidar_wireless) before it connects:
  - record/lidar_odom.jsonl: every rt/utlidar/robot_pose message (x, y, yaw, z in the dog's odometry frame, about
    19 Hz) with both clocks, written by the Stage 3 recorder (hw/dog_record.py OdomRecorder);
  - maps/map_<t_mono_ns>.npz: the LiDAR voxel map (points, odometry frame) and the pose it came with, at most one
    every MAP_EVERY_S seconds, as hw/go2_lidar.py LiveFloorFix saves maps for Stage 3 playback.
twin_replay.py turns these, the camera recording and decisions.jsonl into the camera-beside-twin video.
"""
import time
from pathlib import Path

import numpy as np

MAP_EVERY_S = 1.0


class MapSaver:
    def __init__(self, map_dir: Path, every_s=MAP_EVERY_S):
        self.dir = Path(map_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.every_ns = int(every_s * 1e9)
        self.last = 0
        self.n = 0

    def __call__(self, t, pts, latest_pose):
        if latest_pose is None or t[0] - self.last < self.every_ns:
            return
        self.last = t[0]
        try:
            np.savez_compressed(self.dir / f"map_{t[0]}.npz", points=np.asarray(pts, np.float32),
                                odom=np.asarray(latest_pose[1], float), t_mono_ns=t[0], t_wall_ns=t[1])
            self.n += 1
        except Exception as e:          # a full disk must not stop the run
            print(f"twin_record: map save failed: {e!r}", flush=True)


def attach(real, out):
    from hw.dog_record import OdomRecorder
    out = Path(out)
    (out / "record").mkdir(parents=True, exist_ok=True)
    real.pose_listeners.append(OdomRecorder(out / "record" / "lidar_odom.jsonl"))
    real.voxel_listeners.append(MapSaver(out / "maps"))
    (out / "twin_record.txt").write_text(f"twin recording attached {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
