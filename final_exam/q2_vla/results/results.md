# C. Vision-language-action model (SmolVLA) for the dog's room search

A fine-tuned SmolVLA drives the Go2 X from the room's door to the red chair using only its Gazebo-rendered front
camera image, the instruction and its previous action, choosing one mid-level action at a time that the existing
controllers execute. On 41 held-out rooms (3 seeds each) it succeeded in 0.79 of episodes, below the deterministic
room search of the baseline (0.93) and the privileged expert that produced its training data (0.95). It never
stopped at the wrong place: every failure was a run out of the 120-action budget while wandering. This is a
fine-tuning experiment: SmolVLA was pretrained on robot-arm manipulation data, not on navigation.

![Held-out success](success_heldout.png)

## Result on held-out rooms

| method | floors 1-2 (8 rooms, 24 episodes) | floor 3 (33 rooms, 99 episodes) | all (41 rooms, 123 episodes) |
| :--- | :--- | :--- | :--- |
| baseline: deterministic room search (no images) | 0.792 [0.595, 0.908] | 0.960 [0.901, 0.984] | 0.927 [0.867, 0.961] |
| SmolVLA, fine-tuned | 0.625 [0.427, 0.788] | 0.828 [0.742, 0.890] | **0.789 [0.708, 0.851]** |
| privileged expert | 0.750 [0.551, 0.880] | 1.000 [0.963, 1.000] | 0.951 [0.898, 0.977] |

Success with Wilson 95% intervals. Paired difference (same rooms, seeds and chairs; bootstrap over rooms):
SmolVLA minus search -0.138 [-0.220, -0.065]; SmolVLA minus expert -0.163 [-0.252, -0.081].

- **Failures.** All 26 SmolVLA failures used the full 120 actions without stopping; none stopped at the wrong
  place. In rooms where the chair is visible from the door the policy walks straight to it (median 7 actions per
  successful episode; the expert needs 8). What it does not learn from single frames is the systematic search: the
  expert's scan-point sequence depends on where it has already looked, which one image and the previous action do
  not show.
- **Time.** Over episodes both completed, SmolVLA and the search take about the same simulated time (paired median
  difference +3.9 s, n = 95); SmolVLA and the expert: +0.0 s.
- **Hard rooms are hard for everyone.** On floors 1 and 2 the held-out rooms include room 105, where the dog's start
  outside the door is in contact with a wall and no method moves (0 of 3 for all three), and large rooms where even
  the expert ran out of actions.
- **Compute.** Fine-tuning: 12,000 steps at batch 32 (31 epochs of 12,236 frames) in 67 min on basengd's RTX 4000
  Ada, peak 4.2 GB of GPU memory as logged by LeRobot (100M of the 450M parameters train). Closed loop: 0.23 s of
  wall time per action including the Gazebo render, the policy call and the simulated execution.

## Checkpoint choice (validation rooms, never in the dataset)

Three training rooms (2:200, 2:206, 2:221) were left out of the dataset; each checkpoint ran 5 seeds per room in
closed loop: step 6,000: 10/15; **step 9,000: 11/15**; step 12,000: 10/15. Step 9,000 was used for the held-out
run. (A first pass of this check skipped room 200 for two checkpoints because of a race in starting the policy
server; it was fixed and rerun before the held-out run, and the choice did not change.)

![Training loss](train_loss.png)

## Data

960 expert episodes on the 32 training rooms (30 seeds per room), 916 successful (95%); the 837 successful
episodes outside the validation rooms form the dataset: 12,236 frames. Action mix (all successful episodes):
forward 67%, left 16%, right 11%, stop 7%.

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

## Limits

- Single-frame policy: no memory of where it has looked, apart from the previous action. NaVILA feeds a history of
  frames; this setup did not. Systematic search is where the gap to the baseline comes from.
- Images are Gazebo renders of the tourbot floor model: flat-shaded walls, box chairs, no clutter or people. A real
  camera image is much harder; this result is an upper bound for the visual side.
- Only the room task from the door was learned; the corridor walk, elevator and team behavior stay with the
  existing stack.
- 3 seeds per held-out room (123 episodes per method): the intervals are wide.
- linux3 went offline during the first training run there; the data were collected again and the model trained on
  basengd (same code, seeds and settings).

## Reproduce

```bash
cd ~/Go2X_Tello_Team/building_sim && source /opt/ros/jazzy/setup.bash
python3 vla/collect.py --floor 1 --episodes 30 && python3 vla/collect.py --floor 2 --episodes 30   # expert data, Gazebo
vla/train_basengd.sh            # LeRobot dataset + SmolVLA fine-tune (stops itself by 23:15)
vla/eval_chain_basengd.sh       # checkpoint choice on validation rooms, then held-out closed loop
```

Run logs: `eval/eval_val_*.jsonl`, `eval/eval_heldout_f{1,2,3}.jsonl` (one line per episode), `train_loss.csv`,
`dataset_info.json`.
