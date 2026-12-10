# Phase 2 real runs: runbook for tonight (Dec 9)

Three methods (deterministic, probabilistic, learned; `METHODS.md`) on the real Go2 X, the same code as the
simulation study (`~/Go2X_Tello_Team/phase2/real_dog_search.py`). Score every run on `run_sheet.csv`.

**Status of the code (labels as in the report).** The deterministic and probabilistic methods are the Dec 8 code
plus three shared changes (`METHODS.md`, last section): Measured (sim), Written untested on the real dog in this
form. The learned method has run end to end on the mock dog with a recorded Go2 camera video (subgoals, Qwen
questions, approach; Measured on mock), never with the real LiDAR: Written untested. Run the shadow check for each
method before its first real run.

## 0. Safety (every run)

- A spotter holds the Go2 remote the whole time, within 2 m of the dog.
- **Any key in the terminal stops the dog** (zero velocity, then StopMove). Press a key before driving with the
  remote: over the hotspot the PC cannot see the remote's sticks.
- Walking is 0.3 m/s at most and stops under 0.35 m LiDAR clearance; turns are 30 degree steps in place; a run
  ends after 240 s or 60 motions.
- Battery: check it in the Unitree app before each level; short tests below 50% are fine for the dog.
- Keep people out of the search area during a run (a person crossing in front breaks the approach).

## 1. The props and the search area

Props: three blue chairs (the same model if possible: they are look-alikes), one red Milwaukee toolbox, tables,
the vending machines (fixed), a trash can. No cardboard boxes.

**What hides a chair from the dog.** The camera sits 0.35 m above the floor and sees 74.9 degrees across. It sees
under an open table, so a table alone does not hide a chair. What hides a chair: the vending machines, a wall
corner, or being outside the 74.9 degree view (more than about 37 degrees to the side of the start heading). The
simulation used the same rule: "not visible" means no straight line from the camera to any part of the object
within the view.

**Frame.** Every position is (forward, left) in meters from the dog's start mark, with forward along the dog's start
heading. Mark the start with tape: a line under the dog's front feet and an arrow for the heading.

### Measure before the first run (fill in)

| quantity | value | used by |
| :--- | :--- | :--- |
| start mark: where, relative to the door of room 105 | ______ | all |
| search area depth: from the start mark along the heading to the far edge | D = ______ m | `--room-depth` |
| search area width: across the heading | W = ______ m | `--room-width` |
| distance from the start mark to the search area's near edge | ______ m (0.5 if the area starts right in front) | `--room-door-m` |
| offset of the area's center line, left of the heading positive | ______ m (0 if centered) | `--room-lateral-m` |
| free straight path along the heading from the start | ______ m (needs 3.5 m for the deterministic scan points at 1.5 and 3.0 m) | deterministic |
| vending machines: front-left corner and front-right corner, (forward, left) | (___, ___), (___, ___) | L1, L3 |

The search area is the box the probabilistic and learned methods search: it should cover every place a chair can
be in any layout, the area outside room 105 and the vending machine area. Take the box's depth and width from the
start mark to the farthest prop position plus 0.5 m on each side.

## 2. Layouts (one per level)

Rules, the same as the simulation's scene generator (`phase2/scenes.py`):
- every prop at least 1.2 m from the start mark, 0.25 m from the others, and with a free path for the dog (0.35 m
  from props, 0.3 m from walls) to within 1 m of the target;
- the target chair faces any way; distractor chairs too;
- L2 and L3: the target chair's center within 0.6 m of the toolbox's nearest edge (put it right beside the toolbox,
  a hand's width apart); the other two chairs at least 1.5 m from the toolbox.

Suggested positions (adjust to the measured area; write the final positions on the sheet):

| level | target chair | toolbox | distractor chairs | occluder | check from the start mark |
| :--- | :--- | :--- | :--- | :--- | :--- |
| L0 easy | (3.0, 0.5) | none | none | none | the chair is in the first camera image |
| L1 hidden | in the vending machine area, behind a vending machine's side or around the corner, about (3.5, 2.5) or wherever the machines hide it | none | none | vending machines (tables add clutter, not cover) | the chair is NOT in the first image, not even its legs |
| L2 look-alikes + relation | (3.5, -1.0), beside the toolbox | (3.5, -0.4), beside the target | (2.5, 1.5) and (4.0, 2.0) | none | at least one distractor in the first image |
| L3 hidden + look-alikes + relation | behind or beside the vending machines, as in L1 | beside the target, also hidden | one in view, about (2.5, -1.0); one elsewhere at least 1.5 m from the toolbox, about (4.0, 1.0) | vending machines | target and toolbox NOT in the first image; a distractor IS |

A table and the trash can may stand in the area at any level as clutter (keep them out of the start strip: 1.2 m
ahead of the dog and 0.4 m to each side). Keep the same layout for all 9 runs of a level; put props back on their
tape marks after each run.

**Visibility check.** After placing a level's props, run the shadow check (section 4) once and open
`<run folder>/inputs/step_000.jpg`: that is the dog's first view. Move props until it matches the last column.

## 3. Trial order and time

Three trials per method per level, methods alternating. Run L1, L2, L3 first; L0 only if time is left.

| level | order (D deterministic, P probabilistic, L learned) |
| :--- | :--- |
| L1 | D P L P L D L D P |
| L2 | P L D L D P D P L |
| L3 | L D P D P L P L D |
| L0 (if time) | D P L P L D L D P |

`run_sheet.csv` lists every run in this order with its exact command options.

**Time.** On Dec 8, connected search runs took 7 to 31 s and the SmolVLA runs 67 to 110 s of wall time; here a run
ends at 240 s at most; in simulation (seeds 0 and 1) the median episode ended after 6 to 86 s of simulated time
depending on level and method, the probabilistic method being the slowest (L3 median 86 s), and a few learned
episodes ran to 240 s (`REPORT.md`).

**What the simulation predicts for tonight** (Measured (sim), not a target to tune for): at L2 and L3 the
deterministic and probabilistic methods usually walk to the red toolbox, because OWLv2 boxes the toolbox for the
relation phrase, and they succeed when that stop lands within 0.65 m of the target chair; the learned method usually
stops at the first blue chair it sees, because Qwen3-VL-2B answers "yes" for most chairs. Score what happens; a
stop at the toolbox counts as a success only if the front is within 0.65 m of the target chair. Between runs: put the dog back on the mark and the props on their marks (1 to 2 min), wait for the
WebRTC slot (45 s), score the run (1 min). Plan about 5 minutes per run: 27 runs (L1 to L3) take about 2 h 15 min,
plus about 10 minutes per layout change and the shadow checks (3 methods x 1 min): about 2 h 45 min in all. L0
adds 9 runs, about 45 min.

## 4. Commands

Every command runs on basengd. Paths below assume `cd ~/Go2X_Tello_Team`.

**4.1 Model server (learned method only), before the first learned run.** It loads SmolVLA (subgoal checkpoint
004000) and Qwen3-VL-2B, about 5.3 GB of GPU memory, through the GPU guard (it refuses while MAPLE runs a job):

```bash
rm -f ~/Go2X_Tello_Team/building_sim/results/phase2/logs/STOP_SERVERS   # left by the 17:12 simulation shutdown
tmux new-session -d -s p2-models "~/Go2X_Tello_Team/phase2/serve_p2.sh models"
tail -f ~/Go2X_Tello_Team/building_sim/results/phase2/logs/models_6051.out    # wait for "listening 6051"
```

**MAPLE at 22:00.** MAPLE's held jobs are released by its own crontab at 22:00 today
(`release_exp23_at_2200.sh`). From then on the GPU guard stops the model server within 30 s whenever a MAPLE job
runs, and the learned method fails with a connection error. Run the learned trials before 22:00; after 22:00, check
`logs/models_6051.out` before each learned run (the last line must be "listening 6051", not "PREEMPTED" or
"REFUSED").

GPU memory for the night: the model server 5.3 GB, the search script's OWLv2 2.7 GB, `vla-server` 1.1 GB: about
9.1 GB. Measured latency (real Go2 frames, `latency.json`): OWLv2 0.33 s per frame, a subgoal 0.14 s, a Qwen answer
0.12 s.

**4.2 Common options.** Set these once per level (fill in the measured values):

```bash
cd ~/Go2X_Tello_Team && source .venv/bin/activate
AREA="--room-depth D --room-width W --room-door-m 0.5 --room-lateral-m 0.0"   # from section 1
I1="Find the blue chair and stop in front of it."                              # L0 and L1
I2="Find the blue chair next to the red toolbox and stop in front of it."     # L2 and L3
```

**4.3 Shadow check (no motion sent), before the first real run of each method and after each layout change.** The
real link, camera, LiDAR and timing, a simulated body:

```bash
python phase2/real_dog_search.py --method deterministic --instruction "$I1" --level L1 --trial 0 $AREA --hardware --dog shadow-ap
python phase2/real_dog_search.py --method probabilistic --instruction "$I1" --level L1 --trial 0 $AREA --hardware --dog shadow-ap
python phase2/real_dog_search.py --method learned       --instruction "$I1" --level L1 --trial 0 $AREA --hardware --dog shadow-ap
```

Look at `~/robot-team-data/phase2/<newest>/inputs/step_000.jpg` (the first view) and `decisions.jsonl`; for the
learned method also `memory/` (the memory image should show gray and orange floor around the dog) and `qwen/`.

**4.4 Real run: Aidan types this in his own terminal.** Same line with `--dog wireless-ap` and the trial number:

```bash
python phase2/real_dog_search.py --method learned --instruction "$I2" --level L2 --trial 1 $AREA --hardware --dog wireless-ap
```

`--level`, `--trial` and the instruction go into `header.json`, and the run folder is named
`<time>_<level>_t<trial>_<method>`, so the runs sort themselves. (`$AREA` is ignored by the deterministic method.)
Over the router instead of the hotspot: `--dog wireless-sta --dog-ip <ip>` (see `docs/NETWORK.md`).

## 5. Between runs

1. **WebRTC slot.** The dog has one WebRTC slot. Wait about 45 s after a run's summary line before the next start
   (Dec 8: a start 42 s after the previous close failed with `DataChannelTimeoutError`; `RobotBusyError` means
   another client, such as the Unitree app, holds it: close it). `LocalSignalingPortError`: the dog did not answer
   on ports 9991 and 8081; wait 30 s and retry, it is a connection failure, not a run.
2. **Fresh LiDAR map.** Do not carry the dog right before a run. Walk it to the start mark with the remote (or let
   it stand there 20 s after setting it down) so the LiDAR map holds no stale points inside its own footprint (Dec 8:
   3 runs blocked at the start for this reason).
3. **Start strip clear.** Nothing within 1.2 m ahead and 0.4 m to each side of the dog: a door leaf, a table edge, a
   chair leg (Dec 8: an open door leaf 0.18 to 0.29 m beside the path blocked the start).
4. **Props on their marks**, the target where the layout says.
5. Note anything unusual (a person in view, a slip, a manual stop) in the notes column.

## 6. Scoring each run (`run_sheet.csv`)

Measure with a tape from the dog's front (the head) to the nearest point of each object it stopped near.

| outcome | when |
| :--- | :--- |
| success | the dog stopped with its front at most 0.65 m from the target chair |
| wrong target | it stopped claiming arrival (`summary.json` end reason "stopped at the chair") and the target is farther than 0.65 m; note which object it stopped at (distractor, toolbox, other) |
| search failure | time limit, decision limit, "not found", "chair lost", "approach limit" |
| blocked | "blocked by an obstacle", not within 0.65 m of the target |
| connection failure | an error before the dog moved (WebRTC slot, signaling ports): rerun it, it is not a trial |

Also copy `end_reason`, `decisions` and `duration_s` from `summary.json`, and mark whether anyone stopped the dog by
hand.

## 7. After the session: videos

```bash
cd ~/Go2X_Tello_Team && source .venv/bin/activate
for c in ~/robot-team-data/phase2/*/record/camera.mp4; do
  r=$(dirname $(dirname "$c"))
  grep -q '"dog": "wireless' "$r/header.json" || continue    # real runs only (shadow checks skipped)
  python phase2/make_run_video.py "$r"        # run_video.mp4: the camera with each decision
  python phase2/twin_replay.py "$r"           # twin_video.mp4: the camera beside the 2D LiDAR twin
done
```

Runs with people in view stay on the lab PC (the repository is public).
