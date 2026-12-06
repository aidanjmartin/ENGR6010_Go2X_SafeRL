#!/bin/bash
# Q1 real dog: convert the Stage 3 walks to replay episodes, then test the simulation-trained seed-0 agent on the two
# held-out walks (world-model prediction and actor in shadow; no motion sent).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export DREAMER_DIR=$PWD/third_party/dreamerv3-torch
PY=~/venvs/dreamer/bin/python
HELD_OUT="20261205T231301Z 20261206T011405Z"
$PY final_exam/q1_dreamerv3/real_walks_to_replay.py --data-dir ~/robot-team-data/stage3 --out runs/dreamer/real_eps
$PY final_exam/q1_dreamerv3/eval_real.py --logdir runs/dreamer/go2_nav_s0 --real runs/dreamer/real_eps --walks $HELD_OUT \
  --sim-rollouts final_exam/q1_dreamerv3/results/s0/rollouts --out final_exam/q1_dreamerv3/results/real_s0
mkdir -p final_exam/q1_dreamerv3/data/real
cp runs/dreamer/real_eps/*.npz runs/dreamer/real_eps/summary.json final_exam/q1_dreamerv3/data/real/
