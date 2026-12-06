## Method

**Task.** The in-room part of the mission: the Go2 X starts outside the target room's door (first door in the
floor plan's list), facing in, with the room's chairs placed as in the batch simulation for that seed. Instruction:
"Go into the room, find the red chair, and stop in front of it." Success uses the mission's own rule: the gap
between the dog's front and the red chair is at most 0.65 m when the episode ends. At most 120 actions.

**Two levels, as in NaVILA (Cheng et al., RSS 2025).** A high-level policy reads the dog's front-camera image and
the instruction and outputs one mid-level action; the batch simulation's existing controllers execute it:

| action | execution |
| :--- | :--- |
| forward | walk 0.75 m ahead (shortened to 0.5 or 0.3 m near a wall or chair): `dog_goto`, i.e. A* on the costmap with lidar obstacles, LQR tracking, lidar scan-matching localization |
| left / right | turn 30 deg in place, closed loop on the localization heading |
| stop | end the episode |

**Images.** Gazebo Harmonic renders the dog's front camera (320 x 240, 90 deg horizontal field of view, 0.35 m
above the floor, 0.30 m ahead of the body center) in the tourbot AEB floor world with the mission's chairs
(`vla/gzcam.py`; headless EGL rendering, paused world, one pose set and render per step). The robot's motion is the
batch simulation's dog model (fitted velocity lags, lidar, localization), not Gazebo physics.

**Expert and data.** A privileged expert (`vla/task.py`) knows the red chair's position and whether it is in the
camera's view. Until the chair has been in view it walks the room's scan points (the baseline dog_alone order) and
turns a full circle in 30 deg steps at each; after that it walks the A* path to the chair and stops when the gap
rule holds and the chair is within 25 deg of straight ahead. The expert ran on the training rooms only (floors 1
and 2; floor 3 is entirely held out); each step records the rendered image, the instruction, the previous action
and the expert's action. Only successful expert episodes enter the dataset; three training rooms are kept out as a
validation set for checkpoint choice.

**Model.** SmolVLA (Shukor et al., 2025; 450M parameters: a SmolVLM2-500M vision-language backbone cut to 16 layers
and a flow-matching action expert), loaded from `lerobot/smolvla_base` with LeRobot 0.7.0. SmolVLA was pretrained on
community robot-arm manipulation data (SO-100 arms), not on navigation or legged robots, so this is a fine-tuning
experiment on a new embodiment and action space. Inputs: the camera image (`observation.images.camera1`), the
one-hot previous action (`observation.state`) and the instruction. Output: a chunk of 5 four-dimensional action
vectors (one-hot mid-level action); the arg max of the first is executed, then the policy is queried again. The
vision encoder stays frozen and only the action expert trains (LeRobot's default for SmolVLA: 100M of 450M
parameters), batch 32, 12,000 steps, LeRobot's default optimizer and schedule for SmolVLA.

**Comparison (closed loop, held-out rooms).** Same rooms, seeds and chairs for every method:

- `vla`: the fine-tuned SmolVLA, served from the LeRobot environment (`vla/policy_server.py`) to the
  Gazebo-and-simulation client (`vla/evaluate.py`).
- `expert`: the privileged expert that produced the data (an upper reference, not a fair competitor).
- `search`: the batch simulation's deterministic dog_alone room search from the same door (scan points, full turns,
  the measured OWLv2 detection model, two-detection pin, lidar final approach). This is the Nav2-pattern stack of the
  baseline (A* global plan, LQR tracking, lidar localization); the real Nav2 Gazebo pipeline of `gazebo_videos`
  runs one mission in real time and was not used for the many held-out episodes.
