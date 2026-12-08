# Prompt: build the Question 2 slide deck

You are building a PowerPoint deck (.pptx) for the ENGR6010 final exam, Question 2: a Unitree Go2 X robot dog that
finds a target chair and stops in front of it, using three methods (deterministic, probabilistic and learning-based)
in simulation and on the real robot. You have the same machine and files as the session that produced the material.
Use the pptx skill. Read everything listed under "Sources" before you write a slide.

## Deliverable

- `~/robot-team-data/deck_q2/Q2_go2x_chair_search.pptx`, 16:9, about 15 slides plus an appendix, with speaker notes
  on every slide (2 to 5 sentences: what the slide shows and the one thing to say about it).
- Embed four videos and use stills for the rest (the full set is 148 MB): the deterministic success twin video, one
  probabilistic success twin video, one SmolVLA success run video and one simulation episode. Give each video a
  still as its poster frame.
- Render every slide to an image and look at each one before you finish: no text overflow, no overlapping labels,
  no image stretched out of its aspect ratio, readable at projector size (body text at least 18 pt, chart text
  readable).

## Sources (all in `~/robot-team-data/deck_q2/`, made by `final_exam/q2_vla/real/make_deck_bundle.py`)

- `README.md`: what every file in the bundle is.
- `facts.json`: every number you may quote, each with its source file. **Quote numbers only from facts.json,
  runs.csv or the documents in docs/, and keep the precision they have there.** Do not compute new statistics
  (for example no success rate with a confidence interval from 2 or 3 real runs).
- `runs.csv`: one row per real attempt (16 attempts).
- `docs/README.md` (the Question 2 overview: task, model, training data, the real-robot procedure),
  `docs/results.md` and `docs/method.md` (simulation method and held-out results), `docs/RUNS.md` (the real run
  table with a note per run: what happened and why), `docs/camera_hfov.json` (the camera field of view measurement).
- `charts/*.png`: six charts, already styled. Use them as they are; do not recolor them.
- `media/<run>/`: per real run, `run_video.mp4` (camera with each decision overlaid), `twin_video.mp4` (camera beside
  the 2D digital twin built from the logs), `camera_input_first.jpg` and `camera_input_last.jpg` (the images the
  detector or model received), `twin_start.jpg`, `twin_middle.jpg`, `twin_end.jpg`.
- `sim/`: the simulation episode videos, a still from each, `episodes.json` (each video's outcome),
  `train_loss.png`, `success_heldout_original.png`.
- For deeper detail you may read the code: `~/ENGR6010_Go2X_SafeRL_final_exam/final_exam/q2_vla/`
  (`real_dog_vla.py`, `real_dog_search.py`, `twin_record.py`, `twin_replay.py`, `measure_hfov.py`) and the team
  repository `~/Go2X_Tello_Team` (`building_sim/bsim/belief.py` for the belief search, `perception/pins.py` for the
  detector). Describe what the code does; do not quote code on slides.

## Story and slide plan

1. **Title.** "Finding a chair with the Go2 X: deterministic, probabilistic and learning-based search, in simulation
   and on the real robot." ENGR6010 final exam, Question 2, December 2026.
2. **The task.** The instruction ("Go into the room, find the red chair, and stop in front of it"), the success rule
   (the dog's front at most 0.65 m from the chair), and why this step matters (the last part of a delivery or tour
   after the route planner reaches the door). Source: docs/README.md.
3. **System on the real robot.** Draw a diagram (native shapes, not an image): front camera and LiDAR on the Go2 X ->
   Wi-Fi link (the dog's own hotspot, WebRTC) -> PC: decision maker (one of the three methods; SmolVLA served from
   the GPU), then motion primitives (forward up to 0.75 m at 0.3 m/s, 30 degree turns, stop) -> SafeRL safety layer
   (speed clamps, rate limits, state watchdog, any key stops the dog) -> dog. Note the LiDAR rule: no forward motion
   when an obstacle is within 0.35 m of the body's front in a 0.6 m wide strip. Source: docs/README.md, the code.
4. **The three methods side by side** (a three-column slide):
   - deterministic: OWLv2 open-vocabulary detector; look, turn in 30 degree steps; two detections in a row lock the
     target; steer on the box and stop on the LiDAR distance;
   - probabilistic: a belief map over where the chair can be, updated each look with the detector's measured hit
     rate by distance and its false-alarm density; walk to the viewpoint with the highest expected detection per
     second; commit when 0.9 of the probability is within 0.6 m;
   - learning-based: fine-tuned SmolVLA (450M parameters) reads the camera image, the instruction and its previous
     action and outputs the next action directly.
5. **Training SmolVLA.** Expert demonstrations in a Gazebo model of the building: frames, episodes, action mix
   (facts.json), training time and GPU memory (docs/README.md), `sim/train_loss.png`.
6. **Simulation results.** `charts/sim_heldout_success.png`: deterministic search 0.927, SmolVLA 0.789, privileged
   expert 0.951 on 41 held-out rooms. One sentence on the failure mode from docs/results.md: SmolVLA never stopped
   at the wrong place; every failure ran out of actions while searching.
7. **Simulation example.** Embed one success video from `sim/` (episodes.json gives the outcome); optionally a fail
   still beside it.
8. **Bridging simulation and reality.** Three items: (a) the camera field of view, measured from recorded turns at
   74.9 degrees (docs/camera_hfov.json), so the real image is cropped to the 90 degree view the model trained on;
   (b) shadow mode: the real camera and link with a simulated body and no motion, run before every real attempt;
   (c) the digital twin: each run logs odometry, LiDAR maps and decisions, and `twin_video.mp4` replays them beside
   the camera.
9. **Real results overview.** `charts/real_outcomes_by_method.png` and `charts/real_time_to_target.png`. Say
   plainly how few runs there are and that this is a demonstration, not a statistical comparison.
10. **Deterministic on the real dog.** The success run `media/20261208T202250Z_search_deterministic/` (embed its twin
    video; stills as backup). Numbers from runs.csv: 21.1 s, stopped 0.46 m from the chair.
11. **Probabilistic on the real dog.** `media/20261208T203003Z_search_probabilistic/` (embed the twin video). Two
    looks from the start pinned the chair, and the pin agreed with the stop position to within about 0.07 m
    (docs/RUNS.md notes).
12. **SmolVLA on the real dog.** Embed `media/20261208T204532Z_vla_room/run_video.mp4`. Pair it with
    `charts/smolvla_action_mix.png`: on the real dog it turned left in 71% of its actions against 16% in the
    training data, the same weakness as in simulation (no memory of where it has looked).
13. **Paths.** `charts/real_paths.png`: deterministic and probabilistic walk nearly straight; SmolVLA wanders before
    it finds the target.
14. **What went wrong and what we changed** (from docs/RUNS.md notes): the doorway was 0.62 m wide against the 0.6 m
    strip the walking rule checks; the LiDAR map kept stale points after the dog was carried; several identical
    blue chairs made the tracker switch targets (fixed with a target lock and a box-size gate); 4 of 16 attempts
    failed to connect (the dog serves one WebRTC client at a time; a second Wi-Fi adapter roaming on the same
    channel dropped the link until it was disconnected).
15. **Limitations and next steps.** Few runs; the targets differed by method (the search methods used a blue chair;
    SmolVLA, trained only on "the red chair", used a red toolbox with the blue chair on it; the user counted those
    stops as successes); SmolVLA sees one frame at a time (a frame history, as in NaVILA, is the next step); next,
    the Tello drone, then the dog and drone together.
16. **Appendix.** The full runs table (from runs.csv, set as a native table, small font, split across two slides if
    needed) and `charts/real_detector_scores.png`.

## Honesty rules

- Never call the real results a rate or claim one method is better on the real dog; with 2 to 3 runs each, report
  counts ("2 of 2 runs that moved").
- Say that run 20261208T202122Z physically stopped about 0.31 m from the chair but was logged "blocked" because of a
  tracker bug that was then fixed; count it as the log says (not a success).
- State the target difference on every slide that compares methods on the real dog.
- The simulation and real numbers are different experiments; never put them on one axis.

## Writing style

Active voice, US spelling, no em dashes, short slide text (a headline sentence that states the finding, then at most
four bullets). Every number on a slide must come from a file in Sources. Spell out the first use of OWLv2, VLA and
LiDAR. No IP addresses, network names, serial numbers or personal names on slides or in notes.

## Images of people

Some camera frames show people in the corridor (for example around step 11 of 20261208T204028Z). Do not use a still
with an identifiable face; check every still you place. Videos are fine to embed only if no face is identifiable in
the frames that play; if unsure, use stills instead and say so in the speaker notes.
