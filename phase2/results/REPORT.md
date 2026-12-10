# ENGR 6010 Project Phase 2: a harder chair search for deterministic, probabilistic and learned methods

Lab report, 2026-12-09 (1938 episode results, built 2026-12-09 17:13). Every number traces to a file in `building_sim/results/phase2/`; the numbers in
the text come from `summary.json`, which `phase2/analyze.py` writes from the episode results. Labels:
**Measured (sim)**, **Measured (real)**, **Written untested**, **Plan**.

Files: one JSON per episode in `runs/results/` (committed on branch `aidan/phase2-harder-search` as
`episode_results/`), `runs_nodec/results/` (`episode_results_nodec/`) and `runs_guardcheck/results/`
(`episode_results_guardcheck/`); each episode's decision log, camera frames, memory images and Qwen frames stay in
`runs/episodes/` on basengd (not committed). Code: `phase2/`.

## Summary

- **Measured (sim).** On 38 held-out rooms (seeds 0, 1, 2, 3, 4), the three methods perform similarly on the easy
  and hidden-chair levels: L0 success 0.92 (deterministic),
  0.95 (probabilistic), 0.92 (learned); L1
  0.81, 0.74, 0.80. The one
  clear difference there: at L1 the probabilistic method trails the deterministic one (paired difference
  -0.07 [-0.12,
  -0.01]), because it runs out of decisions. The learned method finds
  the hidden chair fastest (median 8.2 s against
  20.2 s and 41.0 s).
- **Measured (sim).** With look-alike chairs and a goal named by a relation (L2, L3), the learned method falls
  furthest: L3 success 0.11 against 0.40 (deterministic) and
  0.42 (probabilistic); paired difference, learned minus deterministic,
  -0.29 [-0.39,
  -0.18]. Its Qwen3-VL-2B check answers "yes" for distractor chairs
  172 of 218 times at L3, so it stops at the first blue
  chair it meets.
- **Measured (sim).** No method reads the relation. The deterministic and probabilistic methods give OWLv2 the whole
  phrase "blue chair next to the red toolbox", and OWLv2 boxes the red toolbox itself; when they approach anything,
  it is the toolbox, and because the target stands within 0.6 m of it, the stop (often blocked by the toolbox or the
  chair) lands within 0.65 m of the target. Most of their L2 and L3 successes end this way, or at the decision
  limit near the target, rather than with the method stopping at the chair. Counting only episodes in which the
  method itself stopped at the chair ("strict success"), L3 success is
  0.08 (deterministic), 0.08 (probabilistic) and
  0.07 (learned).
- **Measured (sim).** The probabilistic method runs out of decisions: a full turn costs 12 of the 60 decisions, and
  32 of its
  36 L1 failures end at the decision limit.
- **Measured (real).** 25 real Go2 X runs on Dec 10 (section 8): deterministic 4 of 10 successes, probabilistic
  1 of 9, learned 3 of 6 (counts only); blocked approaches (8) and wrong-target stops (4) were the main failures.

## 1. The question

At the Phase 1 difficulty every method sits near the ceiling in simulation (Nov 30: 0.98 to 0.99 for the dog
alone; the deterministic room search 0.93). This study raises the difficulty in the space available tonight (no
building tour) and asks whether the gap between a deterministic, a probabilistic and a learned method shows. Three
difficulty factors (Aidan's choice): a hidden target, look-alike distractors, and a goal named by a relation.

| level | scene | instruction |
| :--- | :--- | :--- |
| L0 easy | one blue chair, visible from the start | "Find the blue chair and stop in front of it." |
| L1 hidden | one blue chair, not visible from the start | same as L0 |
| L2 look-alikes + relation | three blue chairs and a red toolbox; the target is the chair next to the toolbox | "Find the blue chair next to the red toolbox and stop in front of it." |
| L3 hidden + look-alikes + relation | L2, target and toolbox not visible from the start, a distractor visible | same as L2 |

Success: the dog stops with its front at most 0.65 m from the target chair. Limit: 240 s and 60 mid-level decisions
(one decision is one motion primitive: a 30 degree turn, a turn to a heading, a walk to a point, or one closed-loop
approach). Stopping after the method claims arrival while the target is farther is a **wrong-target** failure; every
other failure is a **search failure**. The report adds a **strict success**: a success in which the method itself
ended with "stopped at the chair" (the brief's rule also counts, for example, a stop blocked by the toolbox within
0.65 m of the target).

## 2. Methods

`METHODS.md` states exactly what each method sees and does. In short:

| | deterministic | probabilistic | learned (hybrid) |
| :--- | :--- | :--- | :--- |
| where to look | fixed scan points 1.5 m and 3.0 m along the start heading, a full turn at each | belief map over the search area; next viewpoint by expected detection per second; a full turn at each | SmolVLA subgoal model (camera + LiDAR memory image), grounded on coverage candidates |
| OWLv2 query | the whole object phrase | the whole object phrase | "a blue chair" |
| which chair | first confirmed detection | 0.9 of the belief within 0.6 m | confirmed detection; Qwen3-VL-2B yes or no on the relation (L2, L3) |
| approach, safety | shared | shared | shared |

One decision code runs on the real dog and in simulation (`phase2/real_dog_search.py`; `--dog sim` uses
`phase2/simdog.py`: a simulated clock, the fitted Go2 X motion model, a simulated LiDAR, real OWLv2 on Gazebo renders
and the real learned models).

## 3. Simulation setup

- **Rooms:** the 41 held-out rooms of `results/split.json` (33 on floor 3, 4 each on floors 1 and 2). The dog starts
  just inside each room's first door, facing in. Three rooms (f1_127, f2_226, f2_240) are left out for every
  method: their floor plan leaves less than 1.2 m of free floor ahead of the start (`start_check.json`), which the
  real-run setup requires. 38 rooms remain.
- **Scenes:** `phase2/scenes.py`, one scene per (room, seed, level) from a fixed generator seed (`scenes.json`);
  "visible" means a free line of sight within the 74.9 degree view; cabinets (vending machines) and closed tables
  are the added occluders. Every method meets the same scene (paired). The tables use only scenes that all three
  methods finished, and only seeds whose level covers all 38 rooms (a seed cut short by the 16:58 stop
  would otherwise weigh the first rooms of the job order more). Scenes per level in this build: L0 152, L1 152, L2 152,
  L3 190.
- **Statistics:** Wilson 95% intervals for success; paired differences with 2,000 bootstrap resamples of rooms (all
  seeds of a room together).
- **Predictions:** `PREDICTIONS.md`, written before the first study episode (section 6).

## 4. Results (Measured (sim))

![success by level](figures/success_by_level.png)

### 4.1 Success, failure kinds and time

| level | method | n | success [95% CI] | wrong target | search failure | error | claimed and right | median time to success, s | median decisions (successes) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 | deterministic | 152 | 0.92 [0.87, 0.95] | 0.00 | 0.08 | 0 | 138 of 140 | 6.2 | 1 |
| L0 | probabilistic | 152 | 0.95 [0.90, 0.97] | 0.00 | 0.05 | 0 | 144 of 144 | 7.4 | 3 |
| L0 | learned | 152 | 0.92 [0.87, 0.95] | 0.00 | 0.08 | 0 | 138 of 140 | 6.5 | 1 |
| L1 | deterministic | 152 | 0.81 [0.74, 0.86] | 0.00 | 0.19 | 0 | 123 of 123 | 20.2 | 9 |
| L1 | probabilistic | 152 | 0.74 [0.67, 0.81] | 0.02 | 0.24 | 0 | 105 of 113 | 41.0 | 22 |
| L1 | learned | 152 | 0.80 [0.73, 0.85] | 0.00 | 0.20 | 0 | 121 of 121 | 8.2 | 3 |
| L2 | deterministic | 152 | 0.39 [0.31, 0.47] | 0.22 | 0.39 | 0 | 21 of 59 | 18.1 | 9 |
| L2 | probabilistic | 152 | 0.38 [0.30, 0.45] | 0.24 | 0.39 | 0 | 18 of 57 | 36.9 | 20 |
| L2 | learned | 152 | 0.12 [0.08, 0.18] | 0.69 | 0.19 | 0 | 15 of 18 | 7.0 | 2 |
| L3 | deterministic | 190 | 0.40 [0.33, 0.47] | 0.22 | 0.38 | 0 | 16 of 76 | 18.2 | 9 |
| L3 | probabilistic | 190 | 0.42 [0.35, 0.49] | 0.18 | 0.41 | 0 | 16 of 79 | 63.1 | 40 |
| L3 | learned | 190 | 0.11 [0.07, 0.16] | 0.77 | 0.12 | 0 | 14 of 21 | 8.0 | 2 |

"claimed and right": successes in which the method itself ended with "stopped at the chair".

### 4.2 Paired differences

| level | comparison | paired scenes | difference in success [95% CI] | only the first succeeds | only the second succeeds |
| :--- | :--- | ---: | :--- | ---: | ---: |
| L0 | learned minus deterministic | 152 | +0.000 [+0.000, +0.000] | 0 | 0 |
| L0 | learned minus probabilistic | 152 | -0.026 [-0.079, +0.020] | 5 | 9 |
| L0 | probabilistic minus deterministic | 152 | +0.026 [-0.020, +0.079] | 9 | 5 |
| L1 | learned minus deterministic | 152 | -0.013 [-0.072, +0.059] | 7 | 9 |
| L1 | learned minus probabilistic | 152 | +0.053 [-0.020, +0.132] | 16 | 8 |
| L1 | probabilistic minus deterministic | 152 | -0.066 [-0.125, -0.013] | 3 | 13 |
| L2 | learned minus deterministic | 152 | -0.270 [-0.368, -0.171] | 6 | 47 |
| L2 | learned minus probabilistic | 152 | -0.257 [-0.355, -0.164] | 6 | 45 |
| L2 | probabilistic minus deterministic | 152 | -0.013 [-0.072, +0.053] | 11 | 13 |
| L3 | learned minus deterministic | 190 | -0.289 [-0.390, -0.184] | 8 | 63 |
| L3 | learned minus probabilistic | 190 | -0.305 [-0.411, -0.200] | 9 | 67 |
| L3 | probabilistic minus deterministic | 190 | +0.016 [-0.058, +0.084] | 18 | 15 |

### 4.3 Strict success

| level | method | strict success [95% CI] | comparison | paired difference [95% CI] |
| :--- | :--- | :--- | :--- | :--- |
| L0 | deterministic | 0.91 [0.85, 0.94] | | |
| L0 | probabilistic | 0.95 [0.90, 0.97] | | |
| L0 | learned | 0.91 [0.85, 0.94] | | |
| L0 | | | learned minus deterministic | +0.000 [+0.000, +0.000] |
| L0 | | | learned minus probabilistic | -0.039 [-0.092, +0.007] |
| L0 | | | probabilistic minus deterministic | +0.039 [-0.007, +0.092] |
| L1 | deterministic | 0.81 [0.74, 0.86] | | |
| L1 | probabilistic | 0.69 [0.61, 0.76] | | |
| L1 | learned | 0.80 [0.73, 0.85] | | |
| L1 | | | learned minus deterministic | -0.013 [-0.072, +0.053] |
| L1 | | | learned minus probabilistic | +0.105 [+0.020, +0.197] |
| L1 | | | probabilistic minus deterministic | -0.118 [-0.191, -0.053] |
| L2 | deterministic | 0.14 [0.09, 0.20] | | |
| L2 | probabilistic | 0.12 [0.08, 0.18] | | |
| L2 | learned | 0.10 [0.06, 0.16] | | |
| L2 | | | learned minus deterministic | -0.039 [-0.105, +0.033] |
| L2 | | | learned minus probabilistic | -0.020 [-0.079, +0.039] |
| L2 | | | probabilistic minus deterministic | -0.020 [-0.079, +0.039] |
| L3 | deterministic | 0.08 [0.05, 0.13] | | |
| L3 | probabilistic | 0.08 [0.05, 0.13] | | |
| L3 | learned | 0.07 [0.04, 0.12] | | |
| L3 | | | learned minus deterministic | -0.011 [-0.063, +0.042] |
| L3 | | | learned minus probabilistic | -0.011 [-0.063, +0.037] |
| L3 | | | probabilistic minus deterministic | +0.000 [-0.047, +0.047] |

### 4.4 How the failures ended

| level | method | ends of failed episodes (count) | what the wrong-target stops were near |
| :--- | :--- | :--- | :--- |
| L0 | deterministic | search_failure: approach limit 7; search_failure: blocked by an obstacle 5 | none |
| L0 | probabilistic | search_failure: blocked by an obstacle 7; search_failure: decision limit 1 | none |
| L0 | learned | search_failure: approach limit 7; search_failure: blocked by an obstacle 5 | none |
| L1 | deterministic | search_failure: not found after the last scan point 22; search_failure: blocked by an obstacle 5; search_failure: approach limit 2 | none |
| L1 | probabilistic | search_failure: decision limit 32; search_failure: blocked by an obstacle 4; wrong_target: stopped at the chair 3 | nothing within 0.65 m 3 |
| L1 | learned | search_failure: time limit 11; search_failure: decision limit 9; search_failure: blocked by an obstacle 7; search_failure: approach limit 4 | none |
| L2 | deterministic | search_failure: not found after the last scan point 36; wrong_target: stopped at the chair 34; search_failure: blocked by an obstacle 22; search_failure: decision limit 1 | toolbox 34 |
| L2 | probabilistic | search_failure: decision limit 41; wrong_target: stopped at the chair 36; search_failure: blocked by an obstacle 17; search_failure: not found 1 | toolbox 34; distractor 2 |
| L2 | learned | wrong_target: stopped at the chair 105; search_failure: blocked by an obstacle 22; search_failure: decision limit 4; search_failure: approach limit 2; search_failure: time limit 1 | distractor 96; toolbox 9 |
| L3 | deterministic | search_failure: not found after the last scan point 45; wrong_target: stopped at the chair 42; search_failure: blocked by an obstacle 22; search_failure: decision limit 5 | toolbox 42 |
| L3 | probabilistic | search_failure: decision limit 60; wrong_target: stopped at the chair 34; search_failure: blocked by an obstacle 16; search_failure: not found 1 | toolbox 31; distractor 3 |
| L3 | learned | wrong_target: stopped at the chair 147; search_failure: blocked by an obstacle 14; search_failure: approach limit 6; search_failure: decision limit 2 | distractor 144; toolbox 2; nothing within 0.65 m 1 |

### 4.5 What each method approached at L2 and L3

The object each method was approaching at the end of the episode (the scene object nearest the bearing of the last
tracked box):

| level | method | approached at the end: target | toolbox | distractor | no approach |
| :--- | :--- | ---: | ---: | ---: | ---: |
| L2 | deterministic | 4 | 109 | 2 | 37 |
| L2 | probabilistic | 3 | 53 | 0 | 96 |
| L2 | learned | 31 | 3 | 113 | 5 |
| L3 | deterministic | 8 | 142 | 1 | 39 |
| L3 | probabilistic | 0 | 58 | 1 | 131 |
| L3 | learned | 17 | 0 | 171 | 2 |

When the deterministic and probabilistic methods approach anything, it is almost always the toolbox, because OWLv2
boxes the red toolbox for the phrase "a blue chair next to the red toolbox". The probabilistic method approaches
nothing in most L3 episodes: it runs out of decisions first, and its L3 successes split among stops blocked near the
target, the decision limit reached near the target, and stops at the chair (`runs/results/*_L3_probabilistic.json`,
field `end_reason`). The learned method asks OWLv2 for "a blue chair" and approaches chairs, mostly distractors.

### 4.6 The learned method's models

| level | episodes | Qwen questions | answered yes | model subgoals | coverage-order subgoals |
| :--- | ---: | ---: | ---: | ---: | ---: |
| L0 | 152 | 0 | 0 | 4 | 0 |
| L1 | 152 | 0 | 0 | 796 | 10190 |
| L2 | 152 | 176 | 148 | 390 | 947 |
| L3 | 190 | 237 | 191 | 84 | 68 |

| level | Qwen asked about the target: yes of questions | asked about a distractor: yes of questions |
| :--- | ---: | ---: |
| L2 | 32 of 34 | 116 of 142 |
| L3 | 19 of 19 | 172 of 218 |

Qwen3-VL-2B answers "yes" for nearly every chair it sees, target or distractor, so the check rejects few
distractors. At L1 most subgoals come from the coverage-order fallback (after 4 subgoals without coverage
progress), not from the subgoal model; two L1 scenes of seed 0 (f3_308, f3_341) account for most of the fallback
count (section 7).

### 4.7 Without the decision limit (secondary analysis)

The 60-decision limit ends most probabilistic failures. To see what the limit costs each method, the seed-0 L1 and
L3 scenes ran again with only the 240 s limit (`runs_nodec/`; `sim_batch.py --max-decisions 1000`), same code,
same scenes. This is a secondary analysis: the main results above keep the brief's limit.

| level | method | scenes | success, 60 decisions [95% CI] | success, no decision limit [95% CI] | difference [95% CI] | ends at the time limit without the decision limit |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: |
| L1 | deterministic | 38 | 0.79 [0.64, 0.89] | 0.79 [0.64, 0.89] | +0.000 [+0.000, +0.000] | 0 |
| L1 | probabilistic | 38 | 0.79 [0.64, 0.89] | 0.84 [0.70, 0.93] | +0.053 [+0.000, +0.132] | 0 |
| L1 | learned | 38 | 0.84 [0.70, 0.93] | 0.82 [0.67, 0.91] | -0.026 [-0.079, +0.000] | 5 |
| L3 | deterministic | 38 | 0.39 [0.26, 0.55] | 0.39 [0.26, 0.55] | +0.000 [+0.000, +0.000] | 1 |
| L3 | probabilistic | 38 | 0.37 [0.23, 0.53] | 0.47 [0.32, 0.63] | +0.105 [+0.026, +0.211] | 0 |
| L3 | learned | 38 | 0.11 [0.04, 0.24] | 0.08 [0.03, 0.21] | -0.026 [-0.079, +0.000] | 1 |

Removing the limit helps only the probabilistic method, whose failures end at the limit (L3: +0.11, interval
above zero); it does not change the order of the methods at any level. The deterministic and probabilistic methods
are exactly repeatable in simulation: every one of their episodes that did not reach the limit in the first run
ended the same way at the same simulated time in the second (74 of 76 deterministic, 48 of 76 probabilistic; the
other episodes reached the limit). The learned method is not exactly repeatable: its simulated clock advances by
the measured time of each model call, which varies from run to run, so the camera frames it sees shift slightly.
Two of its 76 episodes (f3_301 L3 and f3_325 L1) ended differently before either run reached 60 decisions, which
explains its small losses in this table (`runs/results/` and `runs_nodec/results/`, field `end_reason`).

## 5. Case notes (Measured (sim))

**One scene, two methods: f3_333, seed 0, L3.** A distractor stands in view from the door; the target chair and the
red toolbox stand behind the start.

![deterministic](figures/case_f3_333_s0_L3_deterministic.png)

The deterministic method walks to its first scan point and turns; OWLv2 boxes the red toolbox (red rectangle), and
the approach to the toolbox ends 0.37 m from the target chair after 14.5 s and 6 decisions: a success by the brief's
rule and a strict success, reached through the toolbox rather than the chair.

![learned](figures/case_f3_333_s0_L3_learned.png)

The learned method confirms the visible distractor at 1 s; Qwen3-VL-2B, shown the frame with the green box, answers
"yes" to "Is this the blue chair next to the red toolbox?" with no toolbox in view, and the method stops at the
distractor at 5 s, 1.07 m from the target: a wrong-target failure.

**The decision budget: f3_307, seed 0, L1, probabilistic.**

![probabilistic](figures/case_f3_307_s0_L1_probabilistic.png)

The probabilistic method walks 0.84 m in 86 s; 50 of its 60 decisions are 30 degree turns (about four full turns at
its viewpoints). It ends at the decision limit 0.67 m from the target chair without confirming it: a search failure.

## 6. Comparison with the predictions

| level | method | predicted | measured [95% CI] | prediction inside the interval |
| :--- | :--- | ---: | :--- | :--- |
| L0 | deterministic | 0.85 | 0.92 [0.87, 0.95] | no |
| L0 | probabilistic | 0.85 | 0.95 [0.90, 0.97] | no |
| L0 | learned | 0.85 | 0.92 [0.87, 0.95] | no |
| L1 | deterministic | 0.60 | 0.81 [0.74, 0.86] | no |
| L1 | probabilistic | 0.65 | 0.74 [0.67, 0.81] | no |
| L1 | learned | 0.70 | 0.80 [0.73, 0.85] | no |
| L2 | deterministic | 0.30 | 0.39 [0.31, 0.47] | no |
| L2 | probabilistic | 0.30 | 0.38 [0.30, 0.45] | no |
| L2 | learned | 0.40 | 0.12 [0.08, 0.18] | no |
| L3 | deterministic | 0.20 | 0.40 [0.33, 0.47] | no |
| L3 | probabilistic | 0.20 | 0.42 [0.35, 0.49] | no |
| L3 | learned | 0.30 | 0.11 [0.07, 0.16] | no |

0 of 12 predicted success rates fall inside the measured 95% interval.

- **Right:** L0 near the ceiling for all three methods with little spread (though higher than predicted); no wrong-target stops at L0 and L1; the
  probabilistic method spending most of its decisions on turns.
- **Wrong:** the learned and probabilistic methods' edge over the deterministic one at L1: the learned method ties
  the deterministic one, and the probabilistic method trails it, spending its decisions on full turns. The learned
  method's edge at L2 and L3. The prediction counted on the Qwen check rejecting some
  distractors; it rejects few, and because the learned method asks OWLv2 for "a blue chair" it never gets the
  toolbox box that carries the other two methods. L3 is no harder than L2 for the deterministic and probabilistic
  methods: the toolbox approach works whether or not the toolbox is visible from the start. L1 was easier than
  predicted for all three. For the deterministic and probabilistic methods at L2 and L3, search failures outnumber
  wrong-target stops, against the prediction.

## 7. Limitations

- **The relation goal is reached by proxy.** The deterministic and probabilistic successes at L2 and L3 come mostly
  from approaching the toolbox (section 4.5). On the real props this depends on the target-to-toolbox spacing, which
  the runbook fixes at the simulation's rule (target center within 0.6 m of the toolbox's nearest edge).
- **A learned-method defect, kept in the study.** In 2 of 152 L1 scenes (f3_308 and f3_341, seed 0) the
  coverage-order fallback re-chose a subgoal at the dog's own pose that added no coverage, until the 240 s limit.
  Every study episode runs the original behavior (`sim_batch.py` passes `--no-fallback-guard`), so all seeds share
  one code version. The real-run code drops such subgoals (on by default); a check on those 2 scenes only
  (`runs_guardcheck/`, outside the tables) shows both episodes moving on, and both still failing.
- **The simulation is kinder than the real dog.** Odometry is exact; OWLv2 frames arrive every 250 ms of simulated
  time, while one OWLv2 frame took 331 ms (median) on the real camera's 1280 by 720 frames with another training job
  on the GPU (`latency.json`); the props are simple shapes on plain walls.
- **The subgoal model meets unfamiliar input.** Its memory image comes from LiDAR here, not from the floor-plan
  coverage of its training, and its task text names a red chair (the trained phrasing); the fallback covers for it.
- **Qwen3-VL-2B** runs with the brief's question and greedy decoding; no prompt was tuned.
- **The learned method's simulation runs vary slightly from run to run** (section 4.7): model calls take measured
  time on the simulated clock, as they would on the dog.
- **The three excluded rooms do not change the picture.** Seed 0, the only seed that ran f1_127, f2_226 and
  f2_240 (before the exclusion), with all 41 rooms kept:

| level | method | n | success [95% CI] | wrong target | search failure | error | claimed and right | median time to success, s | median decisions (successes) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 | deterministic | 41 | 0.83 [0.69, 0.91] | 0.00 | 0.17 | 0 | 34 of 34 | 6.5 | 1 |
| L0 | probabilistic | 41 | 0.90 [0.77, 0.96] | 0.00 | 0.10 | 0 | 37 of 37 | 7.5 | 3 |
| L0 | learned | 41 | 0.83 [0.69, 0.91] | 0.00 | 0.17 | 0 | 34 of 34 | 6.8 | 1 |
| L1 | deterministic | 41 | 0.73 [0.58, 0.84] | 0.00 | 0.27 | 0 | 30 of 30 | 19.6 | 9 |
| L1 | probabilistic | 41 | 0.73 [0.58, 0.84] | 0.00 | 0.27 | 0 | 29 of 30 | 41.1 | 22 |
| L1 | learned | 41 | 0.78 [0.63, 0.88] | 0.00 | 0.22 | 0 | 32 of 32 | 7.9 | 3 |
| L2 | deterministic | 41 | 0.34 [0.22, 0.49] | 0.24 | 0.41 | 0 | 5 of 14 | 13.4 | 5 |
| L2 | probabilistic | 41 | 0.34 [0.22, 0.49] | 0.29 | 0.37 | 0 | 6 of 14 | 13.9 | 6 |
| L2 | learned | 41 | 0.07 [0.03, 0.19] | 0.76 | 0.17 | 0 | 3 of 3 | 7.0 | 2 |
| L3 | deterministic | 41 | 0.37 [0.24, 0.52] | 0.17 | 0.46 | 0 | 4 of 15 | 19.6 | 9 |
| L3 | probabilistic | 41 | 0.34 [0.22, 0.49] | 0.15 | 0.51 | 0 | 3 of 14 | 46.0 | 30 |
| L3 | learned | 41 | 0.12 [0.05, 0.26] | 0.73 | 0.15 | 0 | 5 of 5 | 20.0 | 2 |

## 8. Real runs (Measured (real))

25 runs on Dec 10, 2026, 21:37 to 22:46 UTC, in a building lounge with freely placed props (blue chairs, a red toolbox,
a gray trash can, tables, a chair on its side). The first four used the fixed L2 instruction; the other 21 used
`phase2/trial.py`, which asks only for a typed instruction and, with `--map`, lets the dog map the area by itself
first (two maps, 89 s each, back within 0.37 m of the start). Outcomes are labeled from the dog's last camera frame
and its LiDAR clearance at the stop (`real_labels.csv`); `phase2/real_results.py` writes `run_sheet.csv`,
`tables/real_*.md` and `figures/real_outcomes.png`. Counts only (fewer than 10 runs per method).

| method | runs | success | wrong target | blocked | search failure | software failure | connection failure | strict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deterministic | 10 | 4 | 2 | 2 | 0 | 1 | 1 | 1 |
| probabilistic | 9 | 1 | 1 | 4 | 2 | 0 | 1 | 0 |
| learned | 6 | 3 | 1 | 2 | 0 | 0 | 0 | 1 |

The paper (`paper/paper.pdf`) discusses them. Run videos of runs 221055Z, 221754Z and 224125Z show people and stay
on the lab computer.

## 9. Tests of the real-dog code

- **Measured (real video, no robot).** `phase2/real_dog_search.py --dog mock --test-video` ran all three methods with
  the L2 instruction on a recorded Dec 8 walk (`mock_runs/`): each detected, confirmed or approached boxes, logged
  every decision and ended at its time limit. The learned run saved the subgoal requests' memory images and the
  Qwen frames. The first deterministic run aborted at exit after writing its summary (the mock video reader was still
  running when Python shut down); `main()` now joins that reader, and two further runs exit cleanly. The mock has no
  LiDAR and no motion, so these runs test the code paths, not the search.
- **Measured (real video, no robot).** Model latency and GPU memory (`latency.json`): OWLv2 331 ms per frame,
  subgoal model 135 ms, Qwen3-VL-2B 124 ms (medians); tonight's model set needs about 9.1 GB of the 20.5 GB GPU.
