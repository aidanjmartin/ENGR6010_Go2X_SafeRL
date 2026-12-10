# Phase 2 methods: what each method sees and does

All three methods run the same code, `~/Go2X_Tello_Team/phase2/real_dog_search.py`, on the real Go2 X and in
simulation (`--dog sim`, through `phase2/sim_batch.py` and `phase2/simdog.py`). They share the camera, the detector,
the LiDAR, the motion primitives, the final approach and the safety stops. They differ only in how they choose where
to look and how they decide that a detected chair is the target.

## The task

The dog starts facing into a search area and must stop with its front at most 0.65 m from the target chair.

| level | scene | instruction |
| :--- | :--- | :--- |
| L0 | one blue chair, visible from the start | "Find the blue chair and stop in front of it." |
| L1 | one blue chair, not visible from the start | same as L0 |
| L2 | three blue chairs and a red toolbox; the target is the chair next to the toolbox | "Find the blue chair next to the red toolbox and stop in front of it." |
| L3 | L2 with the target chair and the toolbox not visible from the start | same as L2 |

**Limits, the same for every method:** 240 s and 60 mid-level decisions. A mid-level decision is one motion
primitive: a 30 degree turn, a turn to a heading, one walk to a point, or one closed-loop approach to a chair (the
same unit as the 60 actions of the Dec 8 SmolVLA runs).

## Shared building blocks

| block | what it does |
| :--- | :--- |
| camera | the front camera, 74.9 degree horizontal view (measured on the real dog, `camera_hfov.json`) |
| detector | OWLv2 (`perception/pins.py` OwlPinner, score threshold 0.20, contrast queries "a red chair" and "a gray chair") on the newest frame, about 0.25 s per frame. Boxes whose height puts a 0.85 m chair beyond 11 m (the measured detector range) are dropped |
| LiDAR | obstacle points 0.2 to 0.8 m above the floor: the front clearance (within 0.3 m of the center line) and ranges along any bearing |
| confirmation | two detections in a row on fresh frames without moving, the second within 15 degrees of the first (`confirmed`) |
| walking | 0.3 m/s with heading hold; stops when the front clearance falls under 0.35 m; never walks without a fresh LiDAR map |
| turning | 30 degree steps or turns to a heading, in place, commanded at 1.2 rad/s (SafeRobot clamps to 1.0 rad/s) |
| approach | steers on the tracked box's image column; turns 30 degrees first when the box is more than 0.6 half widths off center; stops when the LiDAR along the chair's bearing shows 0.55 m from the body's front (about 0.1 m of coast follows); an obstacle under 0.35 m that is not the chair ends the run as blocked; ends after 40 s or 6 m; a chair unseen for 1.5 s is lost |
| tracking | a locked chair is followed only by boxes within 15 degrees of its last bearing and not shorter than 0.6 of its last box |
| safety | every command passes SafeRL's SafeRobot (speed and acceleration clamps, state watchdog); any key stops the dog |

## 1. Deterministic

- **Sees:** OWLv2 boxes for the instruction's whole object phrase ("a blue chair" at L0 and L1, "a blue chair next to
  the red toolbox" at L2 and L3), the LiDAR, odometry. No map, no memory.
- **Does:** looks straight ahead from the start; then walks to scan points 1.5 m and 3.0 m along the start heading
  and turns a full circle in 12 steps of 30 degrees at each, looking after each step. The first detection that the
  next frame confirms is the target: it approaches it. A lost chair starts another full turn where the dog stands.
  After the last scan point it ends "not found".

## 2. Probabilistic (belief search)

- **Sees:** the same OWLv2 boxes for the same whole phrase, the LiDAR, odometry, and the search area's size
  (`--room-depth`, `--room-width`, `--room-door-m`, `--room-lateral-m`).
- **Does:** keeps a probability map over the search area (0.2 m cells) of where the target is. Every look updates it
  with the measured OWLv2 sensor model (`results/perception/sensor_model.yaml`: detection rate by distance, ray and
  pixel noise; misses lower the probability of cells in view with a free LiDAR line of sight; a detection raises the
  cells around its position, from the box bearing and the LiDAR range or the box height). It looks twice from the
  start, then repeatedly walks to the viewpoint (1 m lattice) with the highest expected detection probability per
  second of travel and turning, and turns a full circle there. When 0.9 of the probability lies within 0.6 m of one
  point, that point is the pin: it walks to 1.2 m from it, faces it and approaches the box nearest the pin's bearing.

## 3. Learned (hybrid)

- **Sees:** OWLv2 boxes for the noun phrase only ("a blue chair"), the LiDAR, odometry, the search area's size, and
  two learned models on a local server (`phase2/hserver_p2.py`):
  - the Nov 30 SmolVLA subgoal model (`results/hybrid/work/train_subgoal/checkpoints/004000`, 450M parameters, no
    retraining). Its input: the camera image (center-cropped to 4:3 and resized to 320 x 240), a 320 x 240 top-down
    memory image built from the dog's own LiDAR and odometry (`phase2/p2learned.py`: free floor, covered and
    uncovered parts of the search area, the camera's path, rejected candidates), a 10-number state (previous
    subgoal, covered fraction, decision count) and its training text. Its output: a subgoal pose and a "found" score.
  - Qwen3-VL-2B (`results/hybrid/models/qwen3vl2b`, greedy decoding).
- **Does:** asks the subgoal model for the next viewpoint. As in the Nov 30 study, the grounded variant is used (it
  did better on the training rooms: +0.004 against -0.001 success): the subgoal snaps to the nearest of the coverage
  candidates that score at least half of the best one, clipped to 3 m. It walks there, turns to the subgoal's
  heading and looks; the detector also runs while it walks, and a new chair candidate stops the walk. A candidate is
  confirmed by two detections in a row. At L2 and L3, Qwen3-VL-2B gets the candidate's frame with the box drawn in
  green and the question "Look at the chair inside the green rectangle. Is this the blue chair next to the red
  toolbox? Answer yes or no." A "no" rejects the candidate: its position goes into the memory (red) and the search
  continues. At L0 and L1 the check is skipped. A confirmed (and accepted) candidate is approached. When four
  subgoals in a row add less than 1% coverage, the coverage order of the same memory picks the remaining viewpoints
  (as in the Nov 30 stack); when nothing uncovered is left, it ends "not found". On the real dog (not in the
  simulation study, which keeps the original behavior with `--no-fallback-guard`), a coverage-order subgoal that
  moves the dog less than 0.1 m and 0.2 rad and adds no coverage is dropped and never chosen again; without this
  guard the method re-chose such a subgoal until the time limit in 2 simulated L1 scenes.
- **What it cannot do:** the subgoal model was trained on 90 degree renders with a memory drawn from the true floor
  plan and the text "Search the room for the red chair."; here it gets a narrower crop and a LiDAR-built memory. It
  was not retrained.

## Simulation backend (`--dog sim`)

| part | model |
| :--- | :--- |
| clock | simulated: `sleep(dt)` advances the world, so an episode runs faster than real time |
| dog | `building_sim/bsim/robots.py` Dog (fitted Go2 X velocity lags: 0.34 s forward, 0.12 s yaw; 0.70 x 0.31 m body that stops at walls and objects) behind SafeRobot's clamps (0.8 m/s, 1.0 rad/s, 1.0 m/s^2, 2.0 rad/s^2). Odometry is the true pose |
| LiDAR | a 720-ray scan of the floor plan's walls and every object's footprint (0.1 m grid, 8 m), as obstacle-band points, refreshed every 0.2 s |
| camera | Gazebo Harmonic renders (`phase2/p2cam.py`) at the dog's true pose: 640 x 360, 74.9 degrees, 0.35 m high, 0.30 m ahead of the body center, on the AEB floor models; blue chairs with legs, a red toolbox with a black lid, gray cabinets, closed tables |
| detector | the real OWLv2 on each render; a frame every 0.25 s, its result 0.25 s later |
| models | the real SmolVLA and Qwen3-VL-2B; their measured time is added to the simulated clock |

Scenes: `phase2/scenes.py`, the 41 held-out rooms of `results/split.json`, one scene per (room, seed, level) from
a fixed generator seed. The dog starts just inside the room's first door, facing in. Scoring (`sim_batch.py`) uses
the true final pose: success when the front is at most 0.65 m from the target; wrong target when the method stopped
claiming arrival and the target is farther; every other end is a search failure.

## Changes to the Dec 8 code (all methods)

- After a 30 degree turn during the approach, the old box was reused and the dog turned again before a new frame
  arrived (in simulation it spun in place for 40 s). The approach now waits for a frame taken after the turn.
- Boxes whose height puts the chair beyond 11 m are dropped (the Dec 8 run 202122Z and a simulation test locked
  onto a small, far blue object).
- The run ends after 60 mid-level decisions as well as after 240 s (`--max-decisions`, `--t-max`).
