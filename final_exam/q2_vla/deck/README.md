# Question 2 deck bundle

Made by final_exam/q2_vla/real/make_deck_bundle.py. Every number is in facts.json with its source file.

## Files

| file | what it is |
| :--- | :--- |
| facts.json | every quotable number, each with its source file |
| runs.csv | one row per real attempt (method, end, steps, wall time, distance, clearance, success) |
| charts/real_outcomes_by_method.png | real runs that moved and reached the target, per method |
| charts/real_time_to_target.png | wall time of each successful real run |
| charts/real_paths.png | top-down odometry paths of every real run that moved, one panel per method |
| charts/real_detector_scores.png | OWLv2 confidence over time in the real search runs |
| charts/smolvla_action_mix.png | SmolVLA action shares: expert training data vs real runs |
| charts/sim_heldout_success.png | simulation held-out success with 95% intervals |
| sim/*.mp4, sim/*_still.jpg | simulation episodes (camera image the model saw beside a map) and a still each |
| sim/episodes.json | each simulation video's outcome |
| sim/train_loss.png, sim/success_heldout_original.png | the original result plots |
| media/<run>/run_video.mp4 | real camera with each decision overlaid |
| media/<run>/twin_video.mp4 | real camera beside the 2D digital twin from the logs |
| media/<run>/camera_input_first.jpg, camera_input_last.jpg | the first and last image the detector or model received |
| media/<run>/twin_start.jpg, twin_middle.jpg, twin_end.jpg | stills from the twin video |
| docs/ | README.md, results.md, method.md, RUNS.md, camera_hfov.json |

## Real runs with media

- 20261208T195054Z_search_deterministic
- 20261208T195134Z_search_deterministic
- 20261208T195859Z_search_deterministic
- 20261208T201651Z_search_deterministic
- 20261208T201740Z_search_deterministic
- 20261208T202122Z_search_deterministic
- 20261208T202250Z_search_deterministic
- 20261208T202852Z_search_probabilistic
- 20261208T203003Z_search_probabilistic
- 20261208T203317Z_vla_room
- 20261208T204028Z_vla_room
- 20261208T204532Z_vla_room

Colors: deterministic #257de0, probabilistic #f47230, SmolVLA #00b894, reference/expert #9c9c9c.
