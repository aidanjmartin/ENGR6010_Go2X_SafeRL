# Phase 2: finding a named object with a legged robot

**Paper:** [`paper.pdf`](paper.pdf), "Finding a Named Object with a Legged Robot: Deterministic, Probabilistic and Learned Search under Occlusion, Look-Alikes and Relational Goals" (Aidan J. Martin, Middle Tennessee State University, ENGR 6010).

This folder holds the second phase of the project. It compares three ways for a Unitree Go2 X quadruped to find the object an instruction names and stop in front of it: a deterministic scan, a probabilistic belief search, and a learned method (a SmolVLA subgoal model with a Qwen3-VL-2B yes-or-no check). All three use the OWLv2 detector and one shared approach controller. One decision code runs both in the simulation and on the real dog. The simulation study covers 38 held-out rooms at four difficulty levels, with paired scenes (1,938 episodes). On easy and hidden targets the three methods tie. With look-alike chairs and a relational goal, the learned method falls to 0.11 success, against 0.40 and 0.42 for the other two, because the VLM check accepts most look-alikes. In 25 real runs in a building lounge, started by a typed instruction and scored from the dog's own camera and LiDAR, the deterministic method succeeded in 4 of 10 runs, the probabilistic method in 1 of 9 and the learned method in 3 of 6.

**Reproduce.** The paper builds with `paper/build.sh` (tectonic). Its tables (`paper/tables/`) and figures (`paper/figs/`) come from the result files:

- `code/paper_tables.py`, `code/paper_figures.py` and `code/real_results.py` read `results/summary.json`, `results/tables/`, `results/latency.json`, `results/run_sheet.csv` and `results/real_labels.csv`. `code/style.py` gives every method one color, marker and hatch.
- `results/episode_results/` holds one JSON per simulation episode. `code/analyze.py` rebuilds `summary.json` and `tables/` from it.
- The simulation episodes ran with `code/sim_batch.py` and `code/simdog.py` in the Go2X_Tello_Team project, whose Gazebo assets and model checkpoints are not in this repository.
- The real runs used `code/trial.py`, which maps the area when given `--map` and then asks only for the instruction, and `code/real_dog_search.py`. Each run is labeled in `results/real_labels.csv`.

The real-run folders and videos stay on the lab computer: they contain camera recordings, and some show people.
