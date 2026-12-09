# Question 1: a DreamerV3 world model for Go2 X navigation

DreamerV3 learns a model of how the Go2 X's surroundings and motion respond to its velocity commands, then
trains its navigation policy inside that model ("in imagination"). Here it learns to walk to a goal through rooms
and corridors with obstacles, from 2D LiDAR and the goal's position, and its world model is tested on real Go2 X
walks.

Implementation: [dreamerv3-torch](https://github.com/NM512/dreamerv3-torch) (a PyTorch reimplementation of
DreamerV3, Hafner et al., 2023), pinned at commit `6ef8646` and used without changes; `train_dreamer.py` registers
this task with it.

## Inputs and outputs

At each 0.05 s control step (20 Hz) the agent receives a dictionary that DreamerV3's encoder reads:

| input | size | meaning | source on the robot |
| :--- | :--- | :--- | :--- |
| `lidar` | 32 | 2D LiDAR ranges around the body / 4 m, beam 0 straight ahead | the Go2's L1 LiDAR |
| `goal` | 3 | goal distance / 11.3 m, cos and sin of the goal's bearing in the body frame | odometry and the goal |
| `proprio` | 6 | body velocity (vx, vy, yaw rate) / limits, previous action | sport-mode state |

It outputs 3 continuous commands in [-1, 1], scaled to forward 0.5 m/s, sideways 0.3 m/s and yaw rate
0.8 rad/s; on the robot these are the arguments of the sport-mode `Move(vx, vy, wz)` call.

Reward: 2 per meter of progress toward the goal, -0.005 per step, +10 for reaching the goal (within 0.3 m),
-10 for a collision. Success and collision end the episode; 40 s ends it as a timeout.

## Simulation and domain randomization

`go2_dreamer_env.py` wraps the Phase 1 navigation simulator (`go2x/sim/nav_env.py`: planar body, velocity response
with lag and dead time, LiDAR raycast). Every episode draws a new world (`scenes_dr.py`), so the world model learns
obstacle geometry rather than one room:

| scene family | share | layout |
| :--- | :--- | :--- |
| clutter | 50% | a 4 to 8 m room with 2 to 6 boxes and cylinders |
| corridor | 30% | a 6 to 10 m long, 1.5 to 2.4 m wide corridor with baffles from alternating walls |
| turn | 20% | an L-shaped corridor: the goal is around the corner, out of LiDAR sight at the start |

Also drawn every episode: the time constant (0.1 to 0.4 s) and dead time (0 to 0.15 s) of each velocity axis. Drawn
every step: Gaussian LiDAR noise (2 cm) and 2% of beams dropped to max range.

## Training data

**Simulation** (written by `train_dreamer.py` to the run's `train_eps/`, one `.npz` per episode):

1. **Random warm-up (prefill, 5,000 steps):** before any learning, random velocity commands fill the replay buffer
   with bumps, turns and collisions.
2. **Closed-loop exploration and replay:** the agent then acts with its own policy; each transition
   (observation, action, reward, is_first, is_terminal) goes into the replay buffer. One training update runs every
   2 environment steps (train ratio 512 with batches of 16 sequences of 64 steps), on sequences sampled from
   the buffer.
3. **Domain randomization:** as above.

**Real Go2 X** (`real_walks_to_replay.py`): 11 walks of the Go2 X through the AEB first floor (December 5 and 6,
2026), converted into the same episode format.

- Totals: **48 episodes, 26,804 steps (22.3 minutes)**.
- The navigation stack drove these walks (A* route, LQR tracking, a LiDAR obstacle monitor), with a person on
  the handheld remote for takeovers. They are real trajectories, though not hand teleoperation.
- `lidar`: the dog's own L1 LiDAR point cloud (about 3.2 m range), cut to the band 0.2 to 1.6 m above the floor,
  turned into the same 32 beams.
- `proprio`: the measured body velocity. It follows the commands: correlation 0.87 forward, 0.91 yaw rate.
- `action`: the command sent, scaled like the simulation's. The walks ran up to 1.0 m/s and 2.0 rad/s, so fast
  commands saturate at 1.
- `goal`: the point 3 m further along the path the dog actually walked.
- Two walks are held out for testing.

`data/` in this folder holds every prefill episode, an evenly spaced sample of later simulation episodes (40 MB in
all; the full buffer stays on the training PC) and all real episodes (`data/real/`). `data/README.md` lists what
each array holds.

## Training settings (`configs_go2.yaml`)

| setting | value |
| :--- | :--- |
| world model | 512-unit GRU (deterministic state h_t), 32 categorical variables of 32 classes (stochastic state z_t) |
| encoder and decoder | 3-layer, 512-unit MLPs on `lidar`, `goal`, `proprio` (symlog inputs) |
| imagination horizon | 15 steps (0.75 s) |
| discount | 0.99 |
| batch | 16 sequences of 64 steps |
| train ratio | 512 (one update every 2 environment steps) |
| environment steps | about 205,000 for seed 0 (stopped at the first checkpoint past 200,000) |

## Code

| file | role |
| :--- | :--- |
| `go2_dreamer_env.py` | the task: observations, actions, reward, domain randomization |
| `scenes_dr.py` | the three scene families |
| `train_dreamer.py` | trains DreamerV3 (dreamerv3-torch, unchanged) on the task |
| `configs_go2.yaml` | settings, plus a CPU smoke-test setting |
| `evaluate.py` | success, collision and timeout rates on fixed scenes against two baselines; open-loop LiDAR prediction |
| `plot_training.py` | training curves and world-model losses |
| `render_rollouts.py` | top-down videos of evaluation rollouts (room, LiDAR beams, path, commands) |
| `export_data.py` | copies a sample of the replay buffer into `data/` |
| `real_walks_to_replay.py` | real Go2 X walks to replay episodes |
| `eval_real.py` | the world model and actor on held-out real walks (no motion sent) |

## Running it

```bash
bash final_exam/jobs/setup_basengd.sh                       # venv ~/venvs/dreamer, dreamerv3-torch at 6ef8646
python final_exam/q1_dreamerv3/train_dreamer.py --configs go2_nav go2_smoke --logdir /tmp/smoke   # CPU check
python final_exam/q1_dreamerv3/train_dreamer.py --configs go2_nav --logdir runs/dreamer/go2_nav_s0 --seed 0
```

The numbered scripts in `final_exam/jobs/queue_templates/` run training, evaluation, the real-walk tests and the
fine-tune in order, as they ran on basengd.

## Results

- `results/s0/`: the simulation-trained agent, seed 0
  - `eval.md`: success, collision and timeout per scene family, against go-to-goal and random policies, on 100
    fixed scenes per family
  - `training_curve.png`, `world_model_losses.png`
  - `openloop.png`: LiDAR prediction error while the world model imagines up to 15 steps ahead without
    observations
  - `videos/`: 3 rollouts per scene family, and all of them in `all_rollouts.mp4`
- `results/real_s0/`: the same agent on the two held-out real walks (`real_eval.json`)
  - the world model's LiDAR prediction on real data next to simulation
  - the actor in shadow beside the commands the navigation stack sent
- `results/s0_real/`, `results/real_s0_real/`: the agent after about 80,000 more simulation steps with the nine other
  real walks (42 episodes, 23,306 steps) added to its replay buffer (308,542 steps in the buffer at the end), tested
  on the same scenes and held-out walks. It trained on more simulation as well as on the real walks, so a change
  from `s0` cannot be credited to the real walks alone
