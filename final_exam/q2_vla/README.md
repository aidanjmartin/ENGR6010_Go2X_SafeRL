# Question 2: a vision-language-action model that finds an object for the Go2 X

**Task.** "Go into the room, find the red chair, and stop in front of it." The Go2 X starts outside a room's door,
facing in, with several chairs of different colors in the room. It succeeds when it stops with its front at most
0.65 m from the red chair. It sees only its front camera; it has no map of where the chair is.

**Why this task.** Finding a named object in a room it has not seen is the step a building tour or delivery
robot needs after the route planner brings it to the right door, and it needs exactly what a VLA model adds:
reading a language instruction and grounding it in the camera image. The rest of the trip (corridors, doors) is
handled well by the deterministic stack (A* routes, LQR tracking, LiDAR localization), so the model is trained only
for the part where vision and language matter.

**Model.** SmolVLA (450M parameters: a SmolVLM2 vision-language backbone and a flow-matching action expert),
fine-tuned from `lerobot/smolvla_base` with LeRobot 0.7.0. SmolVLA is small enough to fine-tune and run on one
20 GB GPU (basengd's RTX 4000 Ada), and LeRobot ships its training code. It was pretrained on robot-arm
manipulation, not on navigation or legged robots, so this is a fine-tune to a new body and a new action space.

## How it works

Two levels, as in NaVILA (Cheng et al., RSS 2025): the VLA picks one mid-level action from the camera image, the
instruction and its previous action; existing controllers carry it out.

| action | what the dog does |
| :--- | :--- |
| forward | walks 0.75 m straight ahead (0.5 or 0.3 m when an obstacle is closer) |
| left / right | turns 30 degrees in place |
| stop | ends the run |

- **Inputs:** the 320 x 240 front-camera image (`observation.images.camera1`), the one-hot previous action
  (`observation.state`) and the instruction.
- **Output:** a chunk of 5 one-hot action vectors; the arg max of the first is executed, then the model runs again.
- **Training:** the vision encoder stays frozen and the action expert trains (100M of the 450M parameters), batch
  32, 12,000 steps, 67 minutes on the RTX 4000 Ada, peak 4.2 GB of GPU memory.

## Training data (`data/`)

A privileged expert produced the demonstrations in simulation: it knows where the red chair is and whether it is
in the camera's view. Until it has seen the chair it walks the room's scan points and turns a full circle at each;
after that it walks the A* path to the chair and stops in front of it.

- 960 expert episodes in 32 training rooms on floors 1 and 2 of the AEB (Applied Engineering Building) model, 30
  seeds per room, 916 successful. The 837 successful episodes outside the 3 validation rooms form the dataset:
  **12,236 frames**.
- Action mix: forward 67%, left 16%, right 11%, stop 7%.
- Images: Gazebo Harmonic renders of the AEB floor model with the chairs placed for each seed (90 degree
  horizontal view, 0.35 m above the floor). The dog's motion comes from a fitted model of the Go2 X's velocity
  response, LiDAR and localization.
- `data/lerobot_aeb_vla/` is the LeRobot dataset (Parquet, 57 MB); `data/dataset_info.json` lists the training
  and validation rooms.

## Code (`code/`)

Copied from the Go2X_Tello_Team repository (`building_sim/vla/`, commit in `code/SOURCE_COMMIT.txt`), where it runs
inside the building simulation:

| file | role |
| :--- | :--- |
| `task.py` | the room task, the mid-level actions and the privileged expert |
| `gzcam.py` | the Gazebo front camera (headless rendering) |
| `collect.py` | runs the expert and records image, instruction, previous action and expert action |
| `convert.py` | writes the LeRobot dataset |
| `train.sh`, `train_basengd.sh` | the SmolVLA fine-tune |
| `policy_server.py` | serves a checkpoint over a local socket |
| `evaluate.py`, `eval_chain_basengd.sh` | checkpoint choice on validation rooms, then the held-out comparison |

In this folder:

| file | role |
| :--- | :--- |
| `record_vla_episodes.py` | simulation videos: the camera image the model saw and its action, beside a top-down map |
| `real_dog_vla.py` | the same model on the real Go2 X (below) |
| `make_run_video.py` | the video of a real run: the camera with each decision, its scores and the model's input image |

## Results in simulation (`results/`)

Closed loop on **41 held-out rooms** (floor 3 entirely, plus held-out rooms on floors 1 and 2), 3 seeds each, the
same rooms, seeds and chairs for every method. Checkpoint 9,000 was chosen on the validation rooms (11 of 15
successes, against 10 of 15 for checkpoints 6,000 and 12,000).

| method | success [95% interval] |
| :--- | :--- |
| SmolVLA, fine-tuned (camera only) | **0.789** [0.708, 0.851] |
| deterministic room search (no images; detection model, LiDAR approach) | 0.927 [0.867, 0.961] |
| privileged expert (knows the chair position) | 0.951 [0.898, 0.977] |

- The model never stopped at the wrong place: all 26 failures used the full 120 actions while still searching.
- When the chair is visible from the door it walks straight to it (median 7 actions per success; the expert
  needs 8).
- What it does not learn from one frame at a time is systematic search: the expert's scan order depends on where
  it has already looked, which a single image and the previous action do not show. A history of frames (as NaVILA
  uses) is the next step.
- Rendered images are cleaner than a real camera (flat walls, simple chairs, no clutter), so these numbers are an
  upper bound for the visual side.

Videos of held-out episodes: `videos/` (made by `record_vla_episodes.py`; `videos/episodes.json` gives each rerun's
own outcome, since the model samples its actions and a rerun can differ from the logged run).

## On the real Go2 X

`real_dog_vla.py` runs the same checkpoint on the robot. The camera stream comes over the dog's WebRTC link, each
action goes through SafeRL's safety layer (speed clamps, rate limits, a state watchdog), and any key in the
terminal stops the dog.

- forward: 0.3 m/s with heading hold until odometry shows the step; it stops early if LiDAR points 0.2 to 0.8 m
  above the floor appear within 0.35 m ahead, and it does not step at all when the room ahead is shorter than
  0.3 m
- turns: 1.2 rad/s in place
- both end early by the expected coast (measured speed times 0.35 s), so a step lands near its length
- at most 60 actions or 240 s

Procedure (dog on its own hotspot, on basengd):

```bash
# 1. the policy server (GPU)
cd ~/Go2X_Tello_Team/building_sim
~/venvs/vla/bin/python vla/policy_server.py ~/vla_data/train_run1/checkpoints/009000/pretrained_model --port 6011

# 2. shadow run: real link and camera, simulated body, no motion sent
cd ~/Go2X_Tello_Team && source .venv/bin/activate
python ~/ENGR6010_Go2X_SafeRL/final_exam/q2_vla/real_dog_vla.py --hardware --dog shadow-ap

# 3. the real run, after the shadow run's inputs/ images and decisions look right
python ~/ENGR6010_Go2X_SafeRL/final_exam/q2_vla/real_dog_vla.py --hardware --dog wireless-ap
```

Each run writes `~/robot-team-data/vla_room/<time>_vla_room/`:

- `decisions.jsonl`: one line per action, with the action, the scores, the odometry pose and the step result
- `inputs/step_NNN.jpg`: the exact 320 x 240 image the model received
- `record/camera.mp4`: the full camera stream, for the video

`python final_exam/q2_vla/make_run_video.py <run folder>` then writes `run_video.mp4` in the run folder.

`--real-hfov <degrees>` crops the camera to the simulated 90 degree view once the Go2 camera's field of view is
measured; without it the full width is used, which shows the model a wider view than it was trained on.

Tested without the robot (a mock dog fed with a recorded Go2 camera video): 6 actions, forward steps of 0.76 m for
0.75 m, turns of 34 degrees for 30.
