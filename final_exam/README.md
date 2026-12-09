# ENGR 6010 final exam: a world model and a vision-language-action model for the Unitree Go2 X

Aidan J. Martin, ENGR 6010: AI in Robotics, Middle Tennessee State University, Fall 2026.

| question | folder | what it is |
| :--- | :--- | :--- |
| 1. DreamerV3 world model | [`q1_dreamerv3/`](q1_dreamerv3/README.md) | DreamerV3 learns LiDAR goal navigation through rooms and corridors in a domain-randomized simulation; its world model and actor are tested on 11 real Go2 X walks, then fine-tuned with them |
| 2. Dog VLA model training | [`q2_vla/`](q2_vla/README.md) | SmolVLA, fine-tuned to find the red chair in a room from the dog's front camera and stop in front of it; 0.79 success on 41 held-out rooms in simulation; 16 attempts on the real Go2 X (December 8) against a deterministic and a probabilistic detector search ([`q2_vla/real/RUNS.md`](q2_vla/real/RUNS.md)) |

Each folder holds its training data (`data/`), training code, results, and a detailed README. The real Go2 X data
come from the Go2X_Tello_Team project's Stage 3 walks through the AEB first floor (December 2026).

`jobs/` holds the scripts that ran everything on the lab PC (basengd, RTX 4000 Ada): a one-time setup, and numbered
jobs run in order by `run_after_maple.sh`, which starts GPU work only when the lab's other GPU jobs are idle. [`RUNBOOK.md`](RUNBOOK.md) covers the overnight
jobs, how to check on them, and the real Go2 X session for Question 2.

Video: (YouTube link)
