# Brief: ENGR 6010 Project Phase 2, harder chair search (written 2026-12-09 09:40 CST)

You are a detached Claude Code session on basengd. Aidan (MTSU, ENGR 6010 AI in Robotics) is at work and school
today and runs the real Go2 X himself tonight (from about 17:30). Work autonomously, never wait for replies, and keep
`STATUS.md` (next to this file, `~/Go2X_Tello_Team/building_sim/results/phase2/`) current with a timestamped line at
every step: what finished, what runs now, the ETA. If one part blocks, write why in STATUS.md and move on. If you are
resumed after a usage limit or a restart, read STATUS.md first and continue from the last finished step. Every job
you start must be resumable.

## What Aidan asked for (his words)

"for phase2 we cant go around the entire building right now, we just have to work with the space we have and
increase the difficulty of the game and design experiments that are ample hard enough to warrant the shift in success
between deterministic, stochastic, and learning based"

His decisions (from multiple-choice questions):
- Difficulty factors: **hidden target**, **look-alike distractors**, **attribute or relation goal**. (Not chosen: a
  blocked straight path.)
- Learning-based method: **the hybrid learned subgoals**: the Nov 30 SmolVLA subgoal model with the map-memory image
  (`results/hybrid/work/train_subgoal*`, served by `vla/hserver.py`) plus Qwen3-VL-2B (`results/hybrid/models/qwen3vl2b`).
  No retraining.
- Study: **simulation and real**. The simulation gives the sample sizes; tonight's real runs confirm a subset.
- Relation goal handling: **the same instruction to OWLv2** for the deterministic and probabilistic methods. They pass
  the full phrase to the detector; no hand-coded relation rule.
- Props tonight: several **blue chairs**, one **red Milwaukee toolbox**, **tables**, **vending machines**, a **trash
  can**; no cardboard boxes. Space: the area right outside room 105 (robotics club room), the area beyond it with the
  vending machines and the bathroom, and the corridor. Sizes not measured yet.

"Stochastic" in his wording is the probabilistic (belief) search.

## Hard rules

1. **GPU: MAPLE first.** MAPLE lives in `~/Desktop/MAPLE/experiments_v2` (tmux `maple-jobs`). Never read-modify,
   pause, kill, start or release anything in MAPLE. Start every GPU process through
   `building_sim/results/hybrid/gpu_guard.sh` (exit 75 means MAPLE has the GPU: wait and retry, as `htrain.sh` does).
2. **Do not touch the ENGR 6010 final exam jobs.** tmux `final-finetune` (a DreamerV3 run, about 4 GB, until about
   11:15), `~/ENGR6010_Go2X_SafeRL/` and `~/ENGR6010_Go2X_SafeRL_final_exam/` are read-only for you. Copy files out of
   them; never edit, move or delete anything there. Leave tmux `vla-server` and `final-jobs` alone.
3. **No robot motion.** Never connect to the dog with motion enabled (`wireless-ap`, `wireless-sta`). Test real-dog
   code only with `--dog mock` and recorded video. Aidan starts every command that moves the dog, tonight.
4. No sudo, no firmware, Wi-Fi or network changes. No pushing to GitHub. Local commits on a new branch
   `aidan/phase2-harder-search` in `~/Go2X_Tello_Team` are fine; first check that the current branch
   (`aidan/stage3-hardware`) has uncommitted changes and leave them exactly as they are (use a worktree if needed).
5. **Honesty.** Every number in the report traces to a file. Label each claim: Measured (sim), Measured (real),
   Written untested, Plan. Report results whatever order they come out in; do not tune a method on held-out rooms,
   and do not tune one method more than the others. If a method cannot do something, say so.
6. **GPU at night is Aidan's.** Launch no new simulation jobs after 17:00 and have every simulation GPU process stopped
   by 17:20, so the real-dog models have the GPU. Write the final STATUS line then.
7. Writing style for every document: active voice, US spelling, no em dashes, no undefined jargon, one term per
   concept, documents read as the thing itself (not as narration of your work).

## Background you need (read before building, 20 minutes max)

- Yesterday's real session (Dec 8): `~/ENGR6010_Go2X_SafeRL_final_exam/final_exam/q2_vla/` (`README.md`,
  `real/RUNS.md`, `real_dog_search.py`, `real_dog_vla.py`, `make_run_video.py`, `twin_record.py`, `twin_replay.py`,
  `real/camera_hfov.json`). Run data: `~/robot-team-data/vla_room/`. Lessons from those 16 runs: 4 connection
  failures (the dog's single WebRTC slot; signaling ports), 5 of 7 connected deterministic runs "blocked" within
  0.08 m of the start (door leaf, stale LiDAR map after the dog was carried), and a tracker switch to a small far
  blue object (fixed with a box-size gate). The front camera's measured horizontal view is 74.9 degrees.
- The simulation: `building_sim/README.md`, `config.yaml`, `bsim/` (`belief.py`, `hybrid.py`, `learned.py`,
  `dogenv.py`, `maps.py`), `vla/` (`task.py`, `gzcam.py`, `hcam.py`, `hserver.py`, `heval.py`), and the Nov 30 study
  `results/hybrid/REPORT.md`. In the existing simulation, detections come from a geometric model of OWLv2
  (`results/perception/sensor_model.yaml`), not from images. That model cannot be fooled by a look-alike chair and
  cannot read a relation, so **this study runs the real OWLv2 detector (perception/pins.py `OwlPinner`) on Gazebo
  renders for every method.**
- At the current difficulty every method is near the ceiling in simulation (Nov 30: about 0.98 to 0.99 for the dog
  alone; track C SmolVLA mid-level 0.79, deterministic room search 0.93). That is why this study makes the task
  harder.

## The task and levels (identical for every method)

The dog starts at a fixed start pose, facing into a search area. It must stop with its front at most 0.65 m from the
**target** chair. Stopping within 0.65 m of any other chair or object is a **wrong-target** failure (log it
separately from search failures). Limit: the same for every method (use 240 s of simulated time and 60 mid-level
decisions, matching yesterday's real runs; write the limit in the report).

| level | scene | instruction |
| :--- | :--- | :--- |
| L0 easy (reference) | one blue chair, visible from the start | "Find the blue chair and stop in front of it." |
| L1 hidden | one blue chair, not visible from the start (behind an occluder or around a corner) | same as L0 |
| L2 look-alikes + relation | three blue chairs and one red toolbox; the target is the blue chair next to the toolbox (center within 0.6 m of the toolbox's edge); the other two at least 1.5 m from the toolbox; at least one distractor visible from the start | "Find the blue chair next to the red toolbox and stop in front of it." |
| L3 hidden + look-alikes + relation | L2, with the target chair and toolbox not visible from the start and at least one distractor visible from the start | same as L2 |

Simulation scenes: the held-out rooms (`results/split.json`) of the AEB floors, chairs and toolbox placed per (room,
seed, level) with a fixed generator seed. "Not visible from the start" means no line of sight to any part of the
object within the 74.9 degree view at the start pose, using the existing visibility code. Occluders: room geometry,
plus an optional tall cabinet model (a box about 0.9 x 0.75 x 1.8 m, gray, like a vending machine) and a table model
(1.5 x 0.75 x 0.75 m) placed inside the room. Add a red toolbox model (about 0.55 x 0.3 x 0.35 m, red body, black lid)
and enough blue chairs to the render server's object pool (`vla/hcam.py` keeps a pool parked under the floor).

## The three methods (same perception building blocks, same motion, same safety limits)

1. **Deterministic:** yesterday's `real_dog_search.py --method deterministic` logic: fixed scan points along the
   start heading with a full turn at each, two detections in a row pin the target, approach on the box and LiDAR.
   OWLv2 query = the instruction's object phrase ("a blue chair" for L0/L1, "a blue chair next to the red toolbox" for
   L2/L3).
2. **Probabilistic:** yesterday's `--method probabilistic` logic: the belief map over the search area with the
   measured OWLv2 sensor model, next view by expected detection per second, pin at 0.9 of the mass within 0.6 m. Same
   OWLv2 query as the deterministic method.
3. **Learned (hybrid):** the SmolVLA subgoal model with the map-memory image proposes the next viewpoint (as in the
   Nov 30 study, grounded or free, whichever that study found better on training rooms; say which). OWLv2 with the
   query "a blue chair" proposes chair candidates; Qwen3-VL-2B answers yes or no on each confirmed candidate's frame
   for the instruction ("Is this the blue chair next to the red toolbox?" for L2/L3; for L0/L1 the check is skipped).
   A "no" rejects that candidate and the search continues. Greedy decoding. Then the same approach as the other two.

Write a short `METHODS.md` that states exactly what each method sees and does.

**Preferred implementation:** one decision code for simulation and the real dog. Give the real-dog scripts a
simulated dog backend (Gazebo camera frames from the render server, the fitted Go2 X motion model of `bsim/dogenv.py`,
simulated LiDAR from the room map) behind the same interface as the mock and live dogs, and a simulated clock so
episodes run faster than real time. If that cannot work within about 2 hours, fall back to equivalent implementations
inside `bsim` and say so in the report.

## Work plan, in priority order

**Step 1 (by 13:30): the learned method on the real dog.** In a new folder `~/Go2X_Tello_Team/phase2/`, copy (do not
edit in place) `real_dog_search.py`, `real_dog_vla.py`, `make_run_video.py`, `twin_record.py` and `twin_replay.py`
from the final exam folder. Add:
- `--instruction` (full text) to the search script, passed to OWLv2 as described above, kept in `header.json`.
- `--method learned`: the hybrid method above, with the subgoal and Qwen models loaded from a local model server
  (reuse `vla/hserver.py`; start it through `gpu_guard.sh`), the memory image built from the real LiDAR and odometry.
  Log every subgoal, every Qwen question and answer, and every rejected candidate in `decisions.jsonl`, and save the
  frames Qwen saw.
- A `--level` tag (L0 to L3) and `--trial` number written to `header.json`, so tonight's runs sort themselves.
- Test all three methods with `--dog mock --test-video <camera.mp4>` on recorded videos from
  `~/robot-team-data/vla_room/*/record/camera.mp4` (and the `stage3` data if useful). Measure decision latency with
  all models loaded at once beside OWLv2, and the total GPU memory. It must fit in 20 GB with the `vla-server`
  (1.1 GB) still running.

**Step 2: the simulation study.** Build the levels, the object models and the image-based detection, then run in this
order: L3, L1, L2, L0, all three methods per level before the next level. Same rooms, seeds and scenes for every
method (paired). Start with 1 seed on every held-out room (41 rooms); add seeds while time allows. Measure the
throughput early and write the plan with ETAs in STATUS.md. Before the first run, write `PREDICTIONS.md`: for each
level, the expected success of each method and why, from the method design only. Do not edit it afterwards.

**Step 3: report** `REPORT.md` (Markdown, figures in `figures/`): success per method and level with 95% Wilson
intervals; paired differences between methods per level with bootstrap 95% intervals over rooms; wrong-target and
search-failure rates; time to success; a figure of success against level for the three methods; what each failure
looked like (two or three short case notes with render frames). A short section compares the results with
`PREDICTIONS.md`. Keep the report usable at every step.

**Step 4 (by 16:30): tonight's runbook** `PHASE2_RUNBOOK.md` and `run_sheet.csv`:
- A layout for each level in the area outside room 105, the vending machine area and the corridor, using only the
  props above. Tables and vending machines hide the target in L1 and L3; the red Milwaukee toolbox sits next to the
  target chair in L2 and L3, with the other blue chairs as distractors. Give positions relative to the start (meters
  forward and to the left) and leave blanks for Aidan to measure the search area (the probabilistic method needs
  `--room-depth` and `--room-width`).
- A trial order that alternates methods within each level (for example D, P, L, P, L, D, L, D, P), 3 trials per
  method per level, L0 only if time is left. Note how long a full set should take from yesterday's run times plus
  setup.
- The exact commands for each method and level: policy and model servers, the shadow check (`--dog shadow-ap`, no
  motion) before the first real run of each method, then `--dog wireless-ap` in Aidan's own terminal.
- What to check between runs: the dog's WebRTC slot is free (wait about 45 s after a run closes), a fresh LiDAR map
  (do not carry the dog right before a run), the door leaf or table edges clear of the start strip.
- How to score each run on the sheet (success, wrong target, search failure, blocked, connection failure) and how to
  make the run videos afterward.
- Safety: a spotter with the Go2 remote the whole time; any key in the terminal stops the dog.

When everything is done, append `DONE <time>` to STATUS.md.
