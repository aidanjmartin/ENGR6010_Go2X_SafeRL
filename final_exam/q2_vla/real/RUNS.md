# Real Go2 X runs for Question 2 (December 8, 2026)

Every run with `--dog wireless-ap` (the real dog, motion sent), from `~/robot-team-data/vla_room/<run folder>/`
(`summary.json`, `decisions.jsonl`). Shadow runs (no motion sent) are not listed. Targets: a blue-and-white office
chair for the search methods (`--phrase "blue chair"`); a red target for SmolVLA, which was trained on "the red chair"
only (a chair with a red seat in 203317Z, then a red toolbox with the blue chair on it). `--hfov 74.9` in every search run
(`real/camera_hfov.json`). Walked: straight-line odometry distance from the first to the last decision. Chair gap:
the last LiDAR distance from the body's front to the chair along its bearing; success needs at most 0.65 m.

| run folder | method | end (from summary.json) | steps | wall time, s | walked, m | final clearance, m | chair gap, m | stopped by hand | notes |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| 20261208T195054Z | deterministic | blocked by an obstacle | 3 | 7.4 | 0.00 | 0.16 | none | ask | in the doorway; the open door leaf 0.18 to 0.29 m left of the path |
| 20261208T195134Z | deterministic | blocked by an obstacle | 6 | 10.2 | 0.08 | 0.07 | none | ask | room with several blue chairs: the confirming look took another chair, three right turns chasing chairs (bug, fixed: target lock) |
| 20261208T195229Z | deterministic | error: DataChannelTimeoutError | 0 | 15.7 | | | | | no Wi-Fi event in the kernel log; the dog had not freed its one WebRTC slot 42 s after the previous run closed |
| 20261208T195859Z | deterministic | blocked by an obstacle | 3 | 7.5 | 0.00 | 0.05 | none | ask | corridor; LiDAR map points inside the dog's own footprint (stale map after the dog was carried) |
| 20261208T201634Z | deterministic | error: RobotBusyError (another WebRTC client) | 0 | 0.7 | | | | | the dog's one WebRTC slot was taken |
| 20261208T201651Z | deterministic | blocked by an obstacle | 3 | 7.5 | 0.00 | 0.06 | none | ask | |
| 20261208T201740Z | deterministic | blocked by an obstacle | 3 | 7.8 | 0.00 | 0.07 | none | ask | |
| 20261208T202055Z | deterministic | error: LocalSignalingPortError | 0 | 2.3 | | | | | the dog did not answer on its signaling ports (9991, 8081) |
| 20261208T202122Z | deterministic | blocked by an obstacle | 33 | 30.8 | 2.74 | 0.31 | none | ask | walked the corridor to the chair and stopped 0.31 m from the nearest point ahead (safety margin 0.35 m plus coast); at step 20 the tracker had switched to a small far blue object (box 404 to 90 px), so the stop was logged as blocked (bug, fixed: box-size gate) |
| 20261208T202250Z | deterministic | stopped at the chair | 21 | 21.1 | 2.07 | 0.45 | 0.46 | ask | success: chair detected from the start (score 0.541), steered on it, stopped 0.46 m from it |
| 20261208T202852Z | probabilistic | stopped at the chair | 8 | 18.9 | 2.18 | 0.50 | 0.49 | ask | success: two looks from the start pinned the chair (belief mass 0.931, range from the box height); pin x 4.64 m against about 4.61 m from the stop (3.52 + 0.35 body front + 0.49 gap + 0.25 half depth) |
| 20261208T202937Z | probabilistic | error: LocalSignalingPortError | 0 | 2.6 | | | | | the dog did not answer on its signaling ports |
| 20261208T203003Z | probabilistic | stopped at the chair | 11 | 19.9 | 2.34 | 0.49 | 0.49 | ask | success: pinned at mass 0.915; pin x 4.80 m against about 4.87 m from the stop |
| 20261208T203317Z | SmolVLA | max actions | 60 | 109.9 | 0.40 | 1.88 | | ask | failure: target a chair with a red seat at the corridor's end (step 0 image); 47 left turns, 12 forward (5.95 m walked, 3 blocked); wandered into the lobby |
| 20261208T204028Z | SmolVLA | policy chose stop | 35 | 69.4 | 3.04 | 0.26 | | ask | success (the user counts the red toolbox with the blue chair on it as the red target): stopped facing it (step 34 image), 0.26 m LiDAR clearance; a person crossed in front near step 11 |
| 20261208T204532Z | SmolVLA | policy chose stop | 38 | 66.8 | 3.65 | 0.22 | | ask | success, same target; 5 forward steps straight to it, 6 forward requests blocked (no room for a 0.3 m step), turned away and back, stopped facing it at 0.22 m |

Videos: `run_video.mp4` (`make_run_video.py`) and `twin_video.mp4` (`twin_replay.py`, the camera beside the 2D twin) in
each run folder that moved. These runs predate `twin_record.py`, so their twins show the last LiDAR map only (search
runs) or none (SmolVLA).

Not in the repository: the three SmolVLA runs' videos and seven input images (195054Z steps 0 to 2, 195134Z steps 0
and 4, 204028Z step 26, 204532Z step 0), because they show people in the building and the repository is public. They
stay on the lab PC. Every other run folder holds its `run_video.mp4` and `twin_video.mp4`, `decisions.jsonl`,
`summary.json`, `header.json` and up to five of its input images.
