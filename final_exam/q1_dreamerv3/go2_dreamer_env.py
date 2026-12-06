"""The Go2 X velocity-level navigation task with the interface dreamerv3-torch expects.

Built on go2x.sim.nav_env.Go2NavEnv (Phase 1), with three changes for DreamerV3:

1. Observations are a dictionary of named inputs, encoded by DreamerV3's multi-modal encoder:
     lidar    (32,)  2D LiDAR ranges / 4 m, beam 0 straight ahead, counter-clockwise   (exteroceptive, obstacles)
     goal     (3,)   distance to goal / room diagonal bound, cos and sin of the body-frame goal bearing
     proprio  (6,)   body velocity (vx, vy, wz) / limits, previous normalized action
   plus the flags is_first and is_terminal, and three bookkeeping keys the model never reads:
     image          (8, 8, 3) zeros. dreamerv3-torch's preprocess and episode logger require an "image" key; the
                    CNN encoder is switched off (cnn_keys '$^' in configs_go2.yaml), so this placeholder is unused.
     log_success, log_collision   1 on the step that ends the episode that way; dreamerv3-torch sums every log_*
                    key per episode and writes it to metrics.jsonl and TensorBoard.
2. Actions are 3 continuous normalized velocity commands in [-1, 1]: (vx, vy, wz), scaled to 0.5 m/s, 0.3 m/s and
   0.8 rad/s (config/sim.yaml). On the robot these go to the sport-mode Move(vx, vy, wz) call.
3. Domain randomization at every reset: the scene family (scenes_dr.py), the per-axis lag and dead time of the
   velocity response (Phase 1 LagDelayDynamics, unfitted ranges), Gaussian LiDAR noise, and random beam dropouts.

Reward is the Phase 1 reward: 2 per metre of progress toward the goal, -0.005 per step, +10 on reaching the goal
(within 0.3 m), -10 on a collision. Success and collision end the episode (is_terminal); the 40 s limit truncates it
(is_last without is_terminal).

Old-gym step API (obs, reward, done, info), as in dreamerv3-torch's own environments.
"""
import time
import uuid

import numpy as np
from gymnasium import spaces

from go2x.config import load_config
from go2x.sim.nav_env import Go2NavEnv
from scenes_dr import sample_scene_dr

IMAGE_SHAPE = (8, 8, 3)

DR_DEFAULTS = {
    "family_weights": (0.5, 0.3, 0.2),   # clutter, corridor, turn
    "lidar_noise_m": 0.02,               # Gaussian, per beam, per step
    "lidar_dropout": 0.02,               # chance a beam reads max range (a missed return)
}


class Go2DreamerEnv:
    metadata = {}

    def __init__(self, seed=0, dr=None, sim_config=None):
        self.cfg = sim_config or load_config("sim")
        self.dr = {**DR_DEFAULTS, **(dr or {})}
        self.env = Go2NavEnv(self.cfg)
        self.env.reset(seed=seed)          # seeds the env's generator once; later resets continue the stream
        self.rng = self.env.np_random
        self.n_beams = self.env.n_beams
        self.family = None
        self.id = None
        self.reward_range = [-np.inf, np.inf]

    @property
    def observation_space(self):
        box = lambda n, lo=-1.0: spaces.Box(lo, 1.0, (n,), np.float32)
        return spaces.Dict({
            "lidar": box(self.n_beams, 0.0), "goal": box(3), "proprio": box(6),
            "is_first": spaces.Box(0, 1, (), bool), "is_terminal": spaces.Box(0, 1, (), bool),
            "image": spaces.Box(0, 255, IMAGE_SHAPE, np.uint8),
        })

    @property
    def action_space(self):
        space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        space.discrete = False
        return space

    def _split(self, flat):
        """Go2NavEnv's flat observation -> named inputs, with LiDAR noise and dropouts."""
        goal, proprio, lidar = flat[:3], flat[3:9], flat[9:].copy()
        lidar += self.rng.normal(0.0, self.dr["lidar_noise_m"] / self.env.max_range, lidar.shape)
        lidar[self.rng.random(lidar.shape) < self.dr["lidar_dropout"]] = 1.0
        return {"lidar": np.clip(lidar, 0.0, 1.0).astype(np.float32), "goal": goal.astype(np.float32),
                "proprio": proprio.astype(np.float32), "image": np.zeros(IMAGE_SHAPE, np.uint8)}

    def reset(self):
        env = self.env
        env.scene, self.family = sample_scene_dr(self.rng, self.cfg["scene"], env.radius, self.dr["family_weights"])
        env.dynamics.reset(self.rng, env.scene.start)
        env.prev_action = np.zeros(3)
        env.steps = 0
        env.prev_dist = env.goal_polar()[0]
        self.id = f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex}"   # episode file name stem
        obs = self._split(env._obs())
        obs.update(is_first=True, is_terminal=False, log_success=0.0, log_collision=0.0)
        return obs

    def step(self, action):
        if isinstance(action, dict):                # dreamerv3-torch passes {"action": ..., "logprob": ...}
            action = action["action"]
        action = np.asarray(action, dtype=np.float32).reshape(3)
        flat, reward, terminated, truncated, info = self.env.step(action)
        obs = self._split(flat)
        obs.update(is_first=False, is_terminal=bool(terminated),
                   log_success=float(info["is_success"]), log_collision=float(info["collision"]))
        info = {"discount": np.array(0.0 if terminated else 1.0, np.float32), "family": self.family,
                "is_success": bool(info["is_success"]), "collision": bool(info["collision"]),
                "pose": info["pose"], "time_s": info["time_s"]}
        return obs, reward, bool(terminated or truncated), info

    def render(self):
        self.env.render_mode = "rgb_array"
        return self.env.render()

    def close(self):
        self.env.close()
